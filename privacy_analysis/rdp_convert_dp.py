import math
import numpy as np

def compute_eps(orders, rdp, delta):
    """Compute epsilon given a list of RDP values and target delta.
    Args:
        orders: An array (or a scalar) of orders (Renyi散度的阶数).
        rdp: A list (or a scalar) of RDP guarantees (Renyi差分隐私保证值).
        delta: The target delta (隐私失败概率的上限).
    Returns:
        Pair of (eps, optimal_order) (计算得到的epsilon值和最优阶数).
    Raises:
        ValueError: If input is malformed (输入格式错误时抛出).
    """
    # 将输入的orders和rdp转换为一维数组，统一处理标量和数组的情况
    orders_vec = np.atleast_1d(orders)
    rdp_vec = np.atleast_1d(rdp)

    # 检查delta的有效性（必须大于0）
    if delta <= 0:
        raise ValueError("Privacy failure probability bound delta must be >0.")
    # 检查orders和rdp的长度是否一致
    if len(orders_vec) != len(rdp_vec):
        raise ValueError("Input lists must have the same length.")

    eps_vec = []
    # 遍历每个阶数和对应的RDP值，计算epsilon
    for (a, r) in zip(orders_vec, rdp_vec):
        # 检查阶数的有效性（必须大于等于1）
        if a < 1:
            raise ValueError("Renyi divergence order must be >=1.")
        # 检查RDP值的有效性（必须大于等于0）
        if r < 0:
            raise ValueError("Renyi divergence must be >=0.")

        # 计算epsilon的条件判断
        # 若delta平方与exp(-r)-1的和大于等于0，则epsilon为0
        if delta**2 + math.expm1(-r) >= 0:
            eps = 0
        # 若阶数a大于1.01，使用特定公式计算epsilon
        elif a > 1.01:
            eps = (r - (np.log(delta) + np.log(a)) / (a - 1) + np.log((a - 1) / a))
        # 其他情况（阶数接近1），epsilon设为无穷大
        else:
            eps = np.inf
        eps_vec.append(eps)

    # 找到最小epsilon对应的索引，返回最大非负epsilon和最优阶数
    idx_opt = np.argmin(eps_vec)
    return max(0, eps_vec[idx_opt]), orders_vec[idx_opt]


def compute_eps2(orders, rdp, delta):
    """Compute epsilon given a list of RDP values and target delta.
    Args:
        orders: An array (or a scalar) of orders (Renyi散度的阶数).
        rdp: A list (or a scalar) of RDP guarantees (Renyi差分隐私保证值).
        delta: The target delta (隐私失败概率的上限).
    Returns:
        Pair of (eps, optimal_order) (计算得到的epsilon值和最优阶数).
    Raises:
        ValueError: If input is malformed (输入格式错误时抛出).
    """
    r"""Computes epsilon given a list of Renyi Differential Privacy (RDP) values at
    multiple RDP orders and target ``delta``.

    Args:
        orders: An array (or a scalar) of orders (alphas).
        rdp: A list (or a scalar) of RDP guarantees.
        delta: The target delta.

    Returns:
        Pair of epsilon and optimal order alpha.

    Raises:
        ValueError
            If the lengths of ``orders`` and ``rdp`` are not equal.
    """
    # 将输入的orders和rdp转换为一维数组
    orders_vec = np.atleast_1d(orders)
    rdp_vec = np.atleast_1d(rdp)

    # 检查orders和rdp的长度是否一致（带详细错误信息）
    if len(orders_vec) != len(rdp_vec):
        raise ValueError(
            f"Input lists must have the same length.\n"
            f"\torders_vec = {orders_vec}\n"
            f"\trdp_vec = {rdp_vec}\n"
        )

    # 直接使用公式计算每个阶数对应的epsilon
    eps = rdp_vec - math.log(delta) / (orders_vec - 1)

    # 若所有epsilon均为NaN，返回无穷大和NaN
    if np.isnan(eps).all():
        return np.inf, np.nan

    # 找到最小epsilon对应的索引（忽略NaN），返回该epsilon和最优阶数
    idx_opt = np.nanargmin(eps)
    return eps[idx_opt], orders_vec[idx_opt]