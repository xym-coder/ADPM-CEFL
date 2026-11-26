import torch


def _svt(Z, tau):
    """奇异值阈值算子(核范数的近端算子)"""
    U, S, Vh = torch.linalg.svd(Z, full_matrices=False)
    S = torch.clamp(S - tau, min=0)
    return (U * S) @ Vh


def _column_shrink(Z, tau):
    """按列的 l2,1 范数近端算子(列组软阈值)"""
    norms = Z.norm(dim=0, keepdim=True)
    return Z * torch.clamp(1 - tau / norms.clamp_min(1e-12), min=0)


def rpca_partial(X, mask, lam_a, lam_r, iters=50, tol=1e-4):
    """Eq. (12): 部分观测下的低秩 + 列稀疏扰动分解

        min_{L,A} ||L||_* + lam_a ||A||_{2,1} + lam_r / 2 * ||P_Omega(X - L - A)||_F^2

    用块近端梯度(步长 1/lam_r)交替更新 L、A; 未观测坐标不参与拟合, 其值由当前估计填充。
    X 先按观测元素的均方根归一化, 因此 lam_a、lam_r 与更新幅度无关。

    参数:
        X: d x N 更新矩阵(未观测位置为 0)
        mask: d x N 布尔矩阵, 即观测集合 Omega

    返回:
        L, A: 归一化尺度下的低秩分量和扰动分量
        Xn: 归一化后的更新矩阵(用于计算残差)
    """
    scale = X[mask].pow(2).mean().sqrt().clamp_min(1e-12)
    Xn = X / scale
    L = torch.zeros_like(Xn)
    A = torch.zeros_like(Xn)
    for _ in range(iters):
        L_new = _svt(torch.where(mask, Xn - A, L), 1.0 / lam_r)
        A_new = _column_shrink(torch.where(mask, Xn - L_new, A), lam_a / lam_r)
        change = ((L_new - L).norm() + (A_new - A).norm()) / (L.norm() + A.norm() + 1e-12)
        L, A = L_new, A_new
        if change < tol:
            break
    return L, A, Xn
