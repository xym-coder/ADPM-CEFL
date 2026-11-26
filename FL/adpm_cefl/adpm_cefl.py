import copy
import json
import math
import os

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from data.utils.dirichlet_nonIID_data import fed_dataset_NonIID_Dirichlet
from FL.adpm_cefl.aggregation import adaptive_weights, perturbation_estimates
from FL.adpm_cefl.compression import message_bits, sign_quantize, topk_sparsify
from FL.adpm_cefl.dp_mechanisms import MECHANISMS, ClientPrivacy
from FL.adpm_cefl.local_dp_train import local_train_dp
from train_and_validation.validation import validation


def adpm_cefl(train_data, test_data, test_batchsize, num_of_clients, lr, momentum, num_epoch, iters, alpha, seed, q,
              max_norm, sigma, delta, model, device, start_round=0, save_dir=None, cfg=None):
    """ADPM-CEFL 训练流程 (Algorithm 1)。

    sigma 参数在此算法中不使用: 各客户端、各机制的噪声参数由 cfg['epsilons'] 中的目标预算 eps_i 校准得到。
    """
    if save_dir is None:
        save_dir = os.path.join(os.getcwd(), 'saved_states')
    os.makedirs(save_dir, exist_ok=True)

    epsilons = cfg['epsilons']
    assert len(epsilons) == num_of_clients, "adpm_cefl.epsilons 的长度必须等于 num_clients"
    eps_max = max(epsilons)
    rng = np.random.RandomState(seed)

    clients_data_list, weight_of_each_client, batchsize_of_each_client = fed_dataset_NonIID_Dirichlet(
        train_data, num_of_clients, alpha, seed, q)
    test_data_loader = torch.utils.data.DataLoader(test_data, batch_size=test_batchsize, shuffle=False)

    center_model = model.to(device)
    worker = copy.deepcopy(center_model)  # 所有客户端共用的本地训练模型, 每次参与前重置为客户端视角的全局模型
    theta = parameters_to_vector(center_model.parameters()).detach().clone()  # 服务器上的真实全局模型
    theta_b = theta.clone()  # 客户端通过下行压缩消息重建出的全局模型
    d = theta.numel()
    k_u = max(1, int(cfg['k_u_ratio'] * d))
    k_d = max(1, int(cfg['k_d_ratio'] * d))
    quantize = cfg['quantize']

    participants_per_round = max(1, round(cfg['participation_rate'] * num_of_clients))
    planned_rounds = math.ceil(iters * participants_per_round / num_of_clients)
    privacy = [ClientPrivacy(epsilons[i], delta, len(clients_data_list[i]), batchsize_of_each_client[i], num_epoch,
                             d, max_norm, planned_rounds, cfg['mech_cost']) for i in range(num_of_clients)]
    phi = [(eps_max - e) / eps_max for e in epsilons]  # 模型更新调节因子
    residual = [torch.zeros(d, device=device) for _ in range(num_of_clients)]  # 上行误差反馈残差 r_i
    r_s = torch.zeros(d, device=device)  # 下行误差反馈残差 r_s
    v_bar = {}  # 各客户端的 EMA 扰动估计

    ckpt = f"{save_dir}/adpm_cefl_state_round_{start_round}.pt"
    if start_round > 0 and os.path.exists(ckpt):
        s = torch.load(ckpt, map_location=device)
        theta, theta_b, r_s, residual, v_bar = s['theta'], s['theta_b'], s['r_s'], s['residual'], s['v_bar']
        for pr, (rdp, ex) in zip(privacy, s['privacy']):
            pr.rdp_cum, pr.exhausted = rdp, ex

    print("Start ADPM-CEFL")
    for m, c in zip(MECHANISMS, [privacy[0].params[m] for m in MECHANISMS]):
        print(f"  client 0 calibrated {m} parameter: {c:.4f}")

    test_acc_list, test_loss_list = [], []
    stats = {'mechanism_counts': {m: 0 for m in MECHANISMS}, 'uplink_bits': 0, 'downlink_bits': 0, 'rounds': []}

    for i in range(iters):
        current_round = i + start_round
        print(f"Round: {current_round + 1}")

        available = [c for c in range(num_of_clients) if not privacy[c].exhausted]
        if not available:
            print("All clients have exhausted their privacy budgets, stopping.")
            break
        n_sel = min(participants_per_round, len(available))
        selected = sorted(rng.choice(available, n_sel, replace=False).tolist())

        ids, mechs, updates, masks, idx_list = [], [], [], [], []
        for c in selected:
            mech = privacy[c].select_mechanism(i, iters, cfg['alpha_c'])
            if mech is None:  # 本轮任何机制都会超出预算
                privacy[c].exhausted = True
                continue
            vector_to_parameters(theta_b.clone(), worker.parameters())
            local_train_dp(worker, clients_data_list[c], theta_b, mech, privacy[c].params[mech], max_norm, lr,
                           momentum, num_epoch, privacy[c].q, phi[c], device)
            privacy[c].consume(mech)

            # 上行压缩: 误差反馈 Top-k -> 符号均值量化 -> 索引编码
            delta_w = parameters_to_vector(worker.parameters()).detach() - theta_b
            u, idx = topk_sparsify(delta_w + residual[c], k_u)
            residual[c] = residual[c] + delta_w - u
            if quantize:
                u, _ = sign_quantize(u, idx)
            mask = torch.zeros(d, dtype=torch.bool, device=device)
            mask[idx] = True

            ids.append(c)
            mechs.append(mech)
            updates.append(u)
            masks.append(mask)
            idx_list.append(idx)
            stats['mechanism_counts'][mech] += 1
            stats['uplink_bits'] += message_bits(idx, d, quantize)

        if ids:
            # 服务器端: 构造更新矩阵 X 与观测集 Omega, 分解扰动, 自适应加权聚合
            X = torch.stack(updates, dim=1)
            mask = torch.stack(masks, dim=1)
            v_hat = perturbation_estimates(X, mask, cfg)
            pi = torch.tensor([weight_of_each_client[c] for c in ids], dtype=torch.float64)
            pi = pi / pi.sum()
            omega = adaptive_weights(v_hat, [ix.numel() for ix in idx_list], d, pi, ids, v_bar, cfg)
            delta_theta = (X * omega.to(device=X.device, dtype=X.dtype)).sum(dim=1)
            theta = theta + delta_theta

            # 下行压缩: 误差反馈 Top-k + 量化, 广播给客户端重建 theta_b
            dd, idx = topk_sparsify(delta_theta + r_s, k_d)
            r_s = r_s + delta_theta - dd
            if quantize:
                dd, _ = sign_quantize(dd, idx)
            theta_b = theta_b + dd
            stats['downlink_bits'] += message_bits(idx, d, quantize) * len(ids)
            print(f"  participants {ids}, mechanisms {mechs}, weights {[round(w, 3) for w in omega.tolist()]}")

        vector_to_parameters(theta, center_model.parameters())
        test_loss, test_acc = validation(center_model, test_data_loader, device)
        eps_now = [round(p.current_eps(), 2) for p in privacy]
        print(f"Iteration: {current_round + 1}, Test Loss: {test_loss:.2f}, Test Accuracy: {test_acc:.2f} %, "
              f"eps: {eps_now}")
        test_acc_list.append(test_acc)
        test_loss_list.append(test_loss)
        stats['rounds'].append({'round': current_round + 1, 'acc': test_acc, 'eps': eps_now})

        if (current_round + 1) % 100 == 0:
            torch.save({'theta': theta, 'theta_b': theta_b, 'r_s': r_s, 'residual': residual, 'v_bar': v_bar,
                        'privacy': [(p.rdp_cum, p.exhausted) for p in privacy]},
                       f"{save_dir}/adpm_cefl_state_round_{current_round + 1}.pt")

    with open(f"{save_dir}/adpm_cefl_stats.json", 'w') as f:
        json.dump(stats, f)
    print(f"Mechanism counts: {stats['mechanism_counts']}, "
          f"uplink {stats['uplink_bits'] / 8e6:.2f} MB, downlink {stats['downlink_bits'] / 8e6:.2f} MB")

    return [test_loss_list, test_acc_list]
