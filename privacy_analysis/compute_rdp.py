import numpy as np
import math
from scipy import special
from privacy_analysis.rdp_convert_dp import compute_eps


def compute_rdp(q, noise_multiplier, steps, orders):
    """计算采样高斯机制(Sampled Gaussian Mechanism)的RDP (Rényi Differential Privacy)

    参数:
        q: 采样率，表示每个样本被选中的概率
        noise_multiplier: 高斯噪声的标准差与函数L2敏感度的比率
        steps: 总步数/迭代次数
        orders: RDP阶数(可以是数组或标量)

    返回:
        所有阶数下的RDP值(可能包含无穷大)
    """
    if np.isscalar(orders):  # 如果orders是单个数值
        rdp = _compute_rdp(q, noise_multiplier, orders)
    else:  # 如果orders是数组
        rdp = np.array([_compute_rdp(q, noise_multiplier, order) for order in orders])

    return rdp * steps  # RDP具有可加性，总RDP=单步RDP×步数


def _compute_log_a_for_int_alpha(q, sigma, alpha):
    """计算整数阶alpha下的log(A_α)值

    参数:
        q: 采样率
        sigma: 高斯噪声标准差
        alpha: 整数阶RDP阶数

    返回:
        log(A_α)的计算结果
    """
    assert isinstance(alpha, int)  # 确保alpha是整数
    rdp = -np.inf  # 初始化为负无穷

    # 计算二项式展开的各项
    for i in range(alpha + 1):
        # 计算每项的log值
        log_b = (
                math.log(special.binom(alpha, i))  # 二项式系数log
                + i * math.log(q)  # q^i项
                + (alpha - i) * math.log(1 - q)  # (1-q)^{α-i}项
                + (i * i - i) / (2 * (sigma ** 2))  # 高斯机制相关项
        )

        # 在log空间安全地累加各项
        a, b = min(rdp, log_b), max(rdp, log_b)
        if a == -np.inf:  # 处理初始情况
            rdp = b
        else:
            rdp = math.log(math.exp(a - b) + 1) + b

    return float(rdp) / (alpha - 1)  # 根据RDP定义除以(α-1)


def _log_add(logx: float, logy: float) -> float:
    """log空间的安全加法

    参数:
        logx: log空间的第一个数
        logy: log空间的第二个数

    返回:
        log(exp(logx) + exp(logy))
    """
    a, b = min(logx, logy), max(logx, logy)
    if a == -np.inf:  # 如果其中一个数是0(在log空间表示为-∞)
        return b
    return math.log1p(math.exp(a - b)) + b  # 使用log1p提高数值稳定性


def _log_sub(logx: float, logy: float) -> float:
    """log空间的安全减法

    参数:
        logx: 被减数(必须大于等于logy)
        logy: 减数

    返回:
        log(exp(logx) - exp(logy))

    异常:
        如果结果会是负数则抛出ValueError
    """
    if logx < logy:
        raise ValueError("减法结果不能为负")
    if logy == -np.inf:  # 减去0的情况
        return logx
    if logx == logy:  # 相等时结果为0
        return -np.inf

    try:
        return math.log(math.expm1(logx - logy)) + logy  # 使用expm1提高精度
    except OverflowError:
        return logx  # 溢出时返回较大的值


def _log_erfc(x: float) -> float:
    """计算log(erfc(x))，对大x值保持高精度

    参数:
        x: 输入值

    返回:
        log(erfc(x)) = log(1 - erf(x))
    """
    return math.log(2) + special.log_ndtr(-x * 2 ** 0.5)  # 使用scipy的高精度实现


def _compute_log_a_for_frac_alpha(q: float, sigma: float, alpha: float) -> float:
    """计算分数阶alpha下的log(A_α)

    参考: https://arxiv.org/pdf/1908.10530.pdf 第3.3节

    参数:
        q: 采样率
        sigma: 高斯噪声标准差
        alpha: 分数阶RDP阶数

    返回:
        log(A_α)的计算结果
    """
    log_a0, log_a1 = -np.inf, -np.inf  # 初始化两个积分部分
    i = 0
    z0 = sigma ** 2 * math.log(1 / q - 1) + 0.5  # 分割点

    while True:
        coef = special.binom(alpha, i)  # 广义二项式系数
        log_coef = math.log(abs(coef))
        j = alpha - i

        # 计算两项的组成部分
        log_t0 = log_coef + i * math.log(q) + j * math.log(1 - q)
        log_t1 = log_coef + j * math.log(q) + i * math.log(1 - q)

        # 计算误差函数部分
        log_e0 = math.log(0.5) + _log_erfc((i - z0) / (math.sqrt(2) * sigma))
        log_e1 = math.log(0.5) + _log_erfc((z0 - j) / (math.sqrt(2) * sigma))

        # 组合各项
        log_s0 = log_t0 + (i * i - i) / (2 * (sigma ** 2)) + log_e0
        log_s1 = log_t1 + (j * j - j) / (2 * (sigma ** 2)) + log_e1

        # 根据系数符号决定加减
        if coef > 0:
            log_a0 = _log_add(log_a0, log_s0)
            log_a1 = _log_add(log_a1, log_s1)
        else:
            log_a0 = _log_sub(log_a0, log_s0)
            log_a1 = _log_sub(log_a1, log_s1)

        i += 1
        if max(log_s0, log_s1) < -30:  # 当贡献足够小时终止
            break

    return _log_add(log_a0, log_a1) / (alpha - 1)


def _compute_rdp(q, sigma, alpha):
    """计算采样高斯机制在阶数alpha下的RDP

    参数:
        q: 采样率
        sigma: 高斯噪声标准差
        alpha: RDP阶数

    返回:
        给定阶数下的RDP值

    参考:
        - q=1时: [renyi differential privacy,2017,Proposition 7]
        - 0<q<1时: [Renyi Differential Privacy of the Sampled Gaussian Mechanism,2019]
    """
    if q == 0:  # 采样率为0时无隐私损失
        return 0
    if sigma == 0:  # 无噪声时无隐私保护
        return np.inf
    if q == 1.:  # 采样率100%时的简化公式
        return alpha / (2 * sigma ** 2)
    if np.isinf(alpha):  # 无穷阶的情况
        return np.inf

    # 根据alpha是否为整数选择计算方法
    if float(alpha).is_integer():
        return _compute_log_a_for_int_alpha(q, sigma, int(alpha))
    else:
        return _compute_log_a_for_frac_alpha(q, sigma, alpha)


def compute_rdp_randomized_response(p, steps, orders):
    """计算随机响应机制的RDP

    参数:
        p: 随机响应概率
        steps: 总步数
        orders: RDP阶数(数组或标量)

    返回:
        所有阶数下的RDP值
    """
    if np.isscalar(orders):
        rdp = _compute_rdp_randomized_response(p, orders)
    else:
        rdp = np.array([_compute_rdp_randomized_response(p, order) for order in orders])

    return rdp * steps


def _compute_rdp_randomized_response(p, alpha):
    """计算随机响应机制在特定阶数下的RDP

    参数:
        p: 随机响应概率
        alpha: RDP阶数

    返回:
        给定阶数下的RDP值
    """
    from decimal import Decimal  # 使用Decimal提高计算精度
    a = Decimal(p ** alpha)
    b = Decimal((1 - p) ** (1 - alpha))
    c = Decimal(a * b)
    item1 = float((p ** alpha) * ((1 - p) ** (1 - alpha)))
    item2 = float(((1 - p) ** alpha) * (p ** (1 - alpha)))
    rdp = float(math.log(item1 + item2)) / (alpha - 1)
    return rdp