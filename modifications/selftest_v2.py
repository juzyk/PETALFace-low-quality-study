"""Quick CPU check of alpha_v2.py (10 seconds). Run in ~/PETALface:  python selftest_v2.py"""
import sys
sys.path.insert(0, ".")
import torch
from alpha_v2 import QualityAlpha, degrade_batch

torch.manual_seed(0)
x = torch.rand(8, 3, 120, 120) * 2 - 1

net = QualityAlpha()
q = torch.tensor([-0.5, 0.1, 0.3, 0.5, 0.724, 0.9, 1.5, 3.0])
a = net(q)
old = 0.5 + (q - 0.5)
print("q          :", [round(v, 3) for v in q.tolist()])
print("old alpha  :", [round(v, 3) for v in old.tolist()], " <- unbounded")
print("new alpha  :", [round(v, 3) for v in a.view(-1).tolist()], " <- always in (0,1)")
assert a.shape == (8, 1) and (a > 0).all() and (a < 1).all()
a.sum().backward()
assert net.a.grad is not None and net.tau.grad is not None
print("gradients reach a and tau: OK")

y0 = degrade_batch(x, 0, 0, 0)
assert torch.allclose(y0, x, atol=1e-5)
print("degrade with p=0 leaves images unchanged: OK")

y = degrade_batch(x, 1, 1, 1)
assert y.shape == x.shape and y.min() >= -1.001 and y.max() <= 1.001
mse = ((y - x) / 2).pow(2).mean().item()
assert mse > 0
print("degrade with p=1: shape/range OK, mean squared change (0..1 scale) = %.5f" % mse)
print("ALL OK")
