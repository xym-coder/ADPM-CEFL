import math

import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector

from FL.adpm_cefl.dp_mechanisms import sample_noise


def local_train_dp(model, dataset, theta_ref, mech, param, max_norm, lr, momentum, num_epoch, q, phi, device):
    """客户端本地 DP-SGD 训练, 噪声来自当前轮选中的机制 mech。

    每步: 逐样本梯度裁剪(L2 <= max_norm) -> 求和 -> 加 mech 噪声 -> 除以批量 ->
    加上隐私预算调节项 phi * (w - theta_ref) (Eq. 4, theta_ref 为全局参考模型) -> 动量 SGD 更新。
    """
    batch_size = math.floor(len(dataset) * q)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    params = list(model.parameters())
    optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum)
    d = theta_ref.numel()
    model.train()

    for _ in range(num_epoch):
        for data, target in loader:
            data, target = data.to(device).to(torch.float32), target.to(device).to(torch.long)
            acc = torch.zeros(d, device=device)
            for j in range(data.size(0)):
                model.zero_grad()
                loss = F.cross_entropy(model(data[j:j + 1]), target[j:j + 1])
                loss.backward()
                g = torch.cat([p.grad.reshape(-1) for p in params])
                acc += g * torch.clamp(max_norm / (g.norm() + 1e-6), max=1.0)

            noisy = (acc + sample_noise(mech, param, d, max_norm, device)) / data.size(0)
            if phi > 0:
                noisy = noisy + phi * (parameters_to_vector(params).detach() - theta_ref)
            offset = 0
            for p in params:
                n = p.numel()
                p.grad = noisy[offset:offset + n].view_as(p).clone()
                offset += n
            optimizer.step()
