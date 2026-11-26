import math

import torch


def topk_sparsify(x, k):
    """保留绝对值最大的 k 个元素, 返回稀疏向量和排序后的索引"""
    k = min(k, x.numel())
    idx = torch.topk(x.abs(), k, sorted=False).indices.sort().values
    u = torch.zeros_like(x)
    u[idx] = x[idx]
    return u, idx


def sign_quantize(u, idx):
    """Eq. (5): 非零坐标用共享均值幅度 mu 与符号表示"""
    vals = u[idx]
    mu = vals.abs().mean()
    q = torch.zeros_like(u)
    q[idx] = mu * torch.sign(vals)
    return q, mu


def golomb_bits(idx, d):
    """对非零坐标的间隔序列做 Golomb-Rice 编码, 返回编码后的比特数(仿真中只统计长度)"""
    idx = idx.to(torch.int64)
    gaps = torch.diff(idx, prepend=torch.tensor([-1], device=idx.device)) - 1  # >= 0
    mean_gap = max(gaps.double().mean().item(), 1e-9)
    b = max(0, int(round(math.log2(max(mean_gap * math.log(2), 1.0)))))
    return int(((gaps >> b) + 1 + b).sum().item())


def message_bits(idx, d, quantized=True):
    """一条稀疏消息的比特数: Golomb 编码的索引 + 符号位(+ 32 位 mu); 不量化时数值按 32 位计"""
    k = idx.numel()
    value_bits = k + 32 if quantized else 32 * k
    return golomb_bits(idx, d) + value_bits
