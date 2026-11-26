import math

import numpy as np
import torch

# 复用已有的采样高斯机制 RDP 计算
from privacy_analysis.compute_rdp import compute_rdp

# 候选机制集合 M 与 RDP 阶数
MECHANISMS = ['gaussian', 'laplace', 'staircase']
ORDERS = list(range(2, 64)) + [128, 256, 512]


def eps_from_rdp(rdp, delta, orders=ORDERS):
    """Lemma 1: (xi, rho(xi))-RDP -> (eps, delta)-DP, 对所有阶数取最小"""
    orders = np.asarray(orders, dtype=float)
    return float(np.min(np.asarray(rdp) + math.log(1.0 / delta) / (orders - 1)))


def pure_dp_rdp(eps, orders=ORDERS):
    """eps-DP 机制的 RDP 上界: rho(xi) <= min(eps, xi * eps^2 / 2) (Bun & Steinke, 2016)"""
    o = np.asarray(orders, dtype=float)
    return np.minimum(eps, o * eps ** 2 / 2)


def subsampled_pure_eps(eps0, q):
    """纯 eps0-DP 机制在采样率 q 下的隐私放大: eps' = log(1 + q (e^eps0 - 1))"""
    return math.log1p(q * math.expm1(eps0))


def step_rdp(mech, param, q):
    """单步(一次小批量更新)的 RDP 曲线。

    gaussian: param 为噪声乘数 sigma(噪声标准差 = sigma * C)
    laplace / staircase: param 为未放大的单步纯 DP 预算 eps0
    """
    if mech == 'gaussian':
        return compute_rdp(q, param, 1, ORDERS)
    return pure_dp_rdp(subsampled_pure_eps(param, q))


def calibrate(mech, target_eps, delta, steps, q):
    """二分搜索机制参数，使得 steps 步组合后恰好满足 (target_eps, delta)-DP"""
    if mech == 'gaussian':
        lo, hi = 0.5, 500.0  # sigma 越大 eps 越小
        for _ in range(60):
            mid = math.sqrt(lo * hi)
            if eps_from_rdp(step_rdp(mech, mid, q) * steps, delta) > target_eps:
                lo = mid
            else:
                hi = mid
        return hi
    lo, hi = 1e-4, 30.0  # eps0 越大 eps 越大
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if eps_from_rdp(step_rdp(mech, mid, q) * steps, delta) > target_eps:
            hi = mid
        else:
            lo = mid
    return lo


def _sample_staircase(shape, eps, sensitivity, device, dtype):
    """阶梯机制采样 (Geng & Viswanath, 2016), gamma 取最优值 1/(1+e^{eps/2})"""
    b = math.exp(-eps)
    gamma = 1.0 / (1.0 + math.exp(eps / 2))
    sign = torch.randint(0, 2, shape, device=device).to(dtype) * 2 - 1
    u = torch.rand(shape, device=device, dtype=dtype)
    g = torch.floor(torch.log(torch.rand(shape, device=device, dtype=dtype).clamp_min(1e-12)) / math.log(b))
    p0 = gamma / (gamma + (1 - gamma) * b)
    bern = (torch.rand(shape, device=device, dtype=dtype) >= p0).to(dtype)
    x = (1 - bern) * (g + gamma * u) + bern * (g + gamma + (1 - gamma) * u)
    return sign * x * sensitivity


def sample_noise(mech, param, d, max_norm, device, dtype=torch.float32):
    """生成长度为 d 的噪声向量。

    高斯机制按 L2 敏感度 C 校准; 拉普拉斯/阶梯机制按 L1 敏感度 sqrt(d) * C 校准
    """
    if mech == 'gaussian':
        return torch.randn(d, device=device, dtype=dtype) * (param * max_norm)
    delta1 = math.sqrt(d) * max_norm
    if mech == 'laplace':
        scale = delta1 / param
        u = torch.rand(d, device=device, dtype=dtype) - 0.5
        return -scale * torch.sign(u) * torch.log1p(-2 * u.abs()).clamp_min(-60)
    if mech == 'staircase':
        return _sample_staircase((d,), param, delta1, device, dtype)
    raise ValueError(f"Unknown mechanism {mech}")


def noise_std(mech, param, d, max_norm):
    """单坐标噪声标准差(理论值, 阶梯机制用蒙特卡洛估计), 用于效用得分"""
    if mech == 'gaussian':
        return param * max_norm
    delta1 = math.sqrt(d) * max_norm
    if mech == 'laplace':
        return math.sqrt(2) * delta1 / param
    x = _sample_staircase((200000,), param, delta1, 'cpu', torch.float64)
    return float(x.pow(2).mean().sqrt())


class ClientPrivacy:
    """单个客户端的隐私状态: 各机制的校准参数、累计 RDP、机制选择(Eq. 1-2)和预算检查"""

    def __init__(self, eps, delta, num_samples, batch_size, num_epoch, d, max_norm, planned_rounds, mech_cost):
        self.eps = eps
        self.delta = delta
        self.q = batch_size / num_samples
        self.steps_per_round = num_epoch * (num_samples // batch_size)
        self.mech_cost = mech_cost
        planned_steps = max(1, planned_rounds) * self.steps_per_round

        self.params, self.round_rdp, self.std = {}, {}, {}
        for m in MECHANISMS:
            self.params[m] = calibrate(m, eps, delta, planned_steps, self.q)
            self.round_rdp[m] = step_rdp(m, self.params[m], self.q) * self.steps_per_round
            self.std[m] = noise_std(m, self.params[m], d, max_norm)
        self.rdp_cum = np.zeros(len(ORDERS))
        self.exhausted = False

    def current_eps(self):
        return eps_from_rdp(self.rdp_cum, self.delta)

    def select_mechanism(self, t, T, alpha_c):
        """Eq. (1)(2): 在不超出预算的候选机制中选综合得分最高者, 无可行机制返回 None。

        U: 理论噪声幅度得分 = 最小噪声标准差 / 该机制噪声标准差
        P: 隐私得分 = 1 - 本轮消耗占剩余预算的比例
        C: 计算开销(config 中给定的常数)
        训练前期侧重 U, 后期侧重 P, 开销权重 alpha_c 固定
        """
        eps_now = self.current_eps()
        remaining = self.eps - eps_now
        feasible = {}
        for m in MECHANISMS:
            eps_after = eps_from_rdp(self.rdp_cum + self.round_rdp[m], self.delta)
            if eps_after <= self.eps + 1e-9:
                feasible[m] = eps_after - eps_now
        if not feasible:
            return None

        share_u = 0.75 - 0.5 * t / max(T, 1)
        alpha_u = (1 - alpha_c) * share_u
        alpha_p = (1 - alpha_c) * (1 - share_u)
        std_min = min(self.std.values())
        best, best_score = None, -math.inf
        for m, inc in feasible.items():
            u = std_min / self.std[m]
            p = 1.0 - min(1.0, inc / remaining) if remaining > 0 else 0.0
            score = alpha_u * u + alpha_p * p + alpha_c * (1 - self.mech_cost[m])
            if score > best_score:
                best, best_score = m, score
        return best

    def consume(self, mech):
        self.rdp_cum = self.rdp_cum + self.round_rdp[mech]
        # 下一轮任何机制都会超出预算时, 标记预算耗尽并停止其后续上传
        self.exhausted = not any(
            eps_from_rdp(self.rdp_cum + self.round_rdp[m], self.delta) <= self.eps + 1e-9 for m in MECHANISMS)
