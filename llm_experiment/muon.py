"""Muon and momentum SGD optimizers (this repository does NOT implement AdamW).

Implements the update in outline eq. (2.4)-(2.7):
    M_t = mu * M_{t-1} + G_t
    X_0 = M_t / ||M_t||_F
    X_k = a X_{k-1} + [b (X X^T) + c (X X^T)^2] X_{k-1},  (a, b, c) = (3.4445, -4.7750, 2.0315)
    O_t = X_N
    W_t = (1 - lr * wd) W_{t-1} - lr * gamma * O_t,  gamma = rms_scale * sqrt(max(m, n))

With rms_scale = 0.2 the orthogonalized update O_t has RMS ~ 1/sqrt(max(m, n)) and
gamma * O_t has RMS ~ 0.2 (the "update RMS = 0.2" convention of Moonlight / GLM-4.5).
Newton-Schulz iterations run in BF16 (as in DeepSeek-V4 / Jordan's implementation);
wide matrices are transposed first so that X @ X^T is the small square matrix.
"""

import math

import torch


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Approximate the orthogonal factor U V^T of a 2D matrix G with Newton-Schulz.

    Returns a BF16 tensor with the same shape as G, or None if G is non-finite/zero.
    """
    assert G.ndim == 2, "Muon only supports 2D matrices"
    a, b, c = 3.4445, -4.7750, 2.0315

    transposed = False
    X = G
    if X.size(0) > X.size(1):
        # Wide-matrix trick: orthogonalize the transposed (rows <= cols) matrix,
        # so that X @ X^T is (min(m, n), min(m, n)) instead of (max, max).
        X = X.t()
        transposed = True

    norm = X.float().norm()
    if not torch.isfinite(norm) or norm.item() == 0.0:
        return None

    X = (X.float() / (norm + eps)).to(torch.bfloat16)
    for _ in range(int(steps)):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.t()
    return X


class Muon(torch.optim.Optimizer):
    """Muon for 2D hidden weight matrices."""

    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.1,
                 ns_steps=5, rms_scale=0.2, nesterov=False):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                        ns_steps=ns_steps, rms_scale=rms_scale, nesterov=nesterov)
        super().__init__(params, defaults)
        self.last_stats = {"update_rms": 0.0, "update_rms_max": 0.0, "overflow": 0}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        ss = 0.0
        numel = 0
        rms_list = []
        overflow = 0

        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            rms_scale = group["rms_scale"]
            nesterov = group["nesterov"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if not torch.isfinite(g).all():
                    overflow += 1
                    continue

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(mu).add_(g)

                m_in = g.add(buf, alpha=mu) if nesterov else buf
                O = zeropower_via_newtonschulz5(m_in.detach().float(), steps=ns_steps)
                if O is None:
                    overflow += 1
                    continue

                m, n = p.shape
                gamma = rms_scale * math.sqrt(max(m, n))
                if wd != 0:
                    p.mul_(1.0 - lr * wd)
                p.add_(O.to(p.dtype), alpha=-lr * gamma)

                o2 = O.float().pow(2).mean().item()
                upd_rms = math.sqrt(o2) * lr * gamma
                ss += (o2 * (lr * gamma) ** 2) * p.numel()
                numel += p.numel()
                rms_list.append(upd_rms)

        self.last_stats = {
            "update_rms": math.sqrt(ss / numel) if numel > 0 else 0.0,
            "update_rms_max": max(rms_list) if rms_list else 0.0,
            "overflow": overflow,
        }
        return loss


class MomentumSGD(torch.optim.Optimizer):
    """Heavy-ball momentum SGD with optional decoupled weight decay.

    Used for embeddings, output head, norms and biases (and as the SGD baseline).
    Update: buf = mu * buf + g; W = (1 - lr * wd) W - lr * buf.
    """

    def __init__(self, params, lr=0.1, momentum=0.9, weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.last_stats = {"update_rms": 0.0, "update_rms_max": 0.0, "overflow": 0}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        ss = 0.0
        numel = 0
        rms_list = []
        overflow = 0

        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if not torch.isfinite(g).all():
                    overflow += 1
                    continue

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(mu).add_(g)

                if wd != 0:
                    p.mul_(1.0 - lr * wd)
                p.add_(buf, alpha=-lr)

                b2 = buf.float().pow(2).mean().item()
                upd_rms = math.sqrt(b2) * lr
                ss += (b2 * lr * lr) * p.numel()
                numel += p.numel()
                rms_list.append(upd_rms)

        self.last_stats = {
            "update_rms": math.sqrt(ss / numel) if numel > 0 else 0.0,
            "update_rms_max": max(rms_list) if rms_list else 0.0,
            "overflow": overflow,
        }
        return loss
