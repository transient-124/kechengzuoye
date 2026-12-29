"""Muon 正交化更新与 Newton-Schulz 迭代（玩具矩阵实验用）。

参考大纲 2.4 节：
    M_t = mu * M_{t-1} + G_t
    X_0 = M_t / ||M_t||_F
    X_k = a X_{k-1} + [b (X_{k-1} X_{k-1}^T) + c (X_{k-1} X_{k-1}^T)^2] X_{k-1}
    O_t = X_N
本模块只负责极分解因子 / NS 近似，不包含优化器状态更新。
"""
import numpy as np

# Newton-Schulz 五次迭代系数（Jordan 2024；大纲 2.4 节）
NS_A = 3.4445
NS_B = -4.7750
NS_C = 2.0315


def polar_exact(M):
    """精确极分解因子 U V^T，其中 M = U diag(S) V^T。"""
    if not np.isfinite(M).all():
        raise FloatingPointError('non-finite matrix in polar_exact')
    if np.linalg.norm(M) == 0.0:
        return np.zeros_like(M)
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def newton_schulz(M, steps):
    """Newton-Schulz 迭代近似极分解因子。

    先按 Frobenius 范数归一化（加 1e-7 防止除零）；对宽矩阵使用
    X^T X 的等价写法减少计算量（本实验为方阵，转置技巧不触发）。
    """
    a, b, c = NS_A, NS_B, NS_C
    X = M / (np.linalg.norm(M) + 1e-7)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    for _ in range(int(steps)):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


def ns_relative_error(M, steps):
    """相对误差 ||NS_k(M) - polar(M)||_F / ||polar(M)||_F。"""
    O = newton_schulz(M, steps)
    Oe = polar_exact(M)
    denom = np.linalg.norm(Oe)
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(O - Oe) / denom)
