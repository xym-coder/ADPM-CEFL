import torch

from FL.adpm_cefl.rpca import rpca_partial


def perturbation_estimates(X, mask, cfg):
    """Eq. (12)-(14): 分解后计算各客户端每个已上传坐标上的综合扰动估计 v_hat

    v_hat_i = (||A_{Omega_i, i}||^2 + gamma * ||r_i||^2) / k_i, 在归一化尺度下计算
    """
    L, A, Xn = rpca_partial(X, mask, cfg['lambda_A'], cfg['lambda_R'], cfg['rpca_iters'])
    resid = torch.where(mask, Xn - L - A, torch.zeros_like(Xn))
    A_obs = torch.where(mask, A, torch.zeros_like(A))
    k = mask.sum(dim=0).clamp_min(1).to(Xn.dtype)
    return (A_obs.pow(2).sum(dim=0) + cfg['gamma'] * resid.pow(2).sum(dim=0)) / k


def adaptive_weights(v_hat, k_list, d, base_weights, ids, v_bar, cfg):
    """Eq. (15)-(18): EMA 平滑扰动估计 -> 可靠性权重 -> 与 FedAvg 权重凸组合

    参数:
        v_hat: 本轮各参与客户端的扰动估计 (N,)
        k_list: 各客户端上传的坐标数 k_i
        base_weights: FedAvg 基础权重 pi (N,), 和为 1
        ids: 参与客户端编号
        v_bar: 保存各客户端 EMA 状态的字典(原地更新)
    返回:
        最终聚合权重 omega (N,)
    """
    v_hat = v_hat.detach().cpu()
    for j, cid in enumerate(ids):
        if cid not in v_bar:  # 首次参与: 直接用当前估计初始化
            v_bar[cid] = v_hat[j].item()
        else:
            v_bar[cid] = cfg['beta_v'] * v_bar[cid] + (1 - cfg['beta_v']) * v_hat[j].item()
    vb = torch.tensor([v_bar[cid] for cid in ids], dtype=torch.float64)
    c = (torch.tensor(k_list, dtype=torch.float64) / d) ** cfg['beta_c']
    pi = torch.as_tensor(base_weights, dtype=torch.float64)
    w = pi * c * (vb + cfg['tau']) ** (-cfg['p'])
    w_tilde = w / w.sum()
    return (1 - cfg['a']) * pi + cfg['a'] * w_tilde
