"""A batched version of the Muon optimizer.

Same algorithm as torch.optim.Muon (momentum, Nesterov, 5 Newton-Schulz orthogonalization steps, shape-dependent learning rate),
except that matrices of the same shape are stacked and computed together. Our model has a set of small matrices per band, over three hundred in all; one by one costs 0.28 s more per step.
"""

from __future__ import annotations

import math

import torch

COEF = (3.4445, -4.7750, 2.0315)


def orthogonalize(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """g: [count, rows, cols]; returns a tensor of the same shape whose singular values are all close to 1"""
    x = g.bfloat16()
    tall = x.shape[1] > x.shape[2]
    if tall:
        x = x.mT
    x = x / x.float().flatten(1).norm(dim=1).clamp_min(eps).to(x.dtype)[:, None, None]
    a, b, c = COEF
    for _ in range(steps):
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return (x.mT if tall else x).to(g.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1e-3, weight_decay: float = 0.1, momentum: float = 0.95):
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay, "momentum": momentum})

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, wd, mom = group["lr"], group["weight_decay"], group["momentum"]
            shapes: dict[tuple, list] = {}
            for p in group["params"]:
                if p.grad is not None:
                    shapes.setdefault(tuple(p.shape), []).append(p)
            for shape, ps in shapes.items():
                for p in ps:
                    if not self.state[p]:
                        self.state[p]["momentum_buffer"] = torch.zeros_like(p)
                bufs, grads = [self.state[p]["momentum_buffer"] for p in ps], [p.grad for p in ps]
                torch._foreach_lerp_(bufs, grads, 1.0 - mom)
                upd = orthogonalize(torch.stack(torch._foreach_lerp(grads, bufs, mom)))
                if wd:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
                torch._foreach_add_(ps, list(upd.unbind(0)), alpha=-lr * math.sqrt(max(1.0, shape[0] / shape[1])))


def _check() -> None:
    """Compare with PyTorch's built-in one, and time both"""
    import time

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    shapes = [(1152, 384), (384, 1152)] * 6 + [(256, 384), (128, 256), (256, 128)] * 60 + [(8 * n, 256) for n in range(4, 64)]
    a = [torch.nn.Parameter(torch.randn(s, device=dev) * 0.05) for s in shapes]
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    one, two = torch.optim.Muon(a, lr=1e-2, weight_decay=0.01, momentum=0.95), Muon(b, lr=1e-2, weight_decay=0.01, momentum=0.95)
    start = [p.detach().clone() for p in a]
    for k in range(5):
        for x, y in zip(a, b):
            x.grad = torch.randn_like(x); y.grad = x.grad.clone()
        times = []
        for o in (one, two):
            t = time.perf_counter(); o.step()
            if dev == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
    worst = max(float((x - y).norm() / (x - s).norm()) for x, y, s in zip(a, b, start))
    print(f"relative difference of the update after 5 steps {worst:.4f}, official {times[0] * 1000:.0f} ms, batched {times[1] * 1000:.0f} ms")
    assert worst < 0.05


if __name__ == "__main__":
    _check()
