"""The 8-bit AMX products against FP64 references. Skipped where the CPU has no AMX."""

import unittest
from types import SimpleNamespace

import torch

from milk_asr import _amx, _q4, runtime


def release(n, k):
    """A random 4-bit layer with 128-wide rotation, as the folding code reads it."""
    q = torch.randint(-8, 8, (n, k)).float()
    scales = (torch.rand(n, k // 128) * 0.01 + 0.001).half().float()
    weight = q * scales.repeat_interleave(128, 1)
    return SimpleNamespace(
        in_features=k, out_features=n, scales=scales, hadamard_block=128, bias=torch.randn(n),
        dequantize=lambda _: weight, integers=(q + 8).to(torch.uint8),
    )


def product(layer):
    return _amx.AmxLinear(layer.dequantize(None), layer.bias, 128, layer.scales)


def decoding(layer):
    q = layer.integers.view(layer.out_features, -1, 2, 64)
    packed = q[:, :, 0] | q[:, :, 1] << 4
    dense = torch.empty(layer.out_features, layer.in_features, device="meta")
    return _q4.Q4Linear(None, layer.scales, dense, layer.bias, 128, packed=packed)


def reference(layer, x):
    weight = runtime._apply_block_hadamard(layer.dequantize(None).clone(), 128)
    return x.double() @ weight.double().T + layer.bias.double()


def error(y, ref):
    return ((y.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()


@unittest.skipIf(_amx.kernel() is None, "needs AMX")
class Products(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_linear(self):
        for m, n, k in ((1, 32, 128), (37, 1000, 768), (48, 768, 2304)):
            layer = release(n, k)
            linear = product(layer)
            self.assertTrue(linear.eight)
            x = torch.randn(m, k) * torch.logspace(-6, 6, m)[:, None]
            ref = reference(layer, x)
            for limbs, limit in ((3, 5e-7), (2, 1e-4)):
                linear.limbs = limbs
                y = linear(x)
                self.assertEqual(y.shape, ref.shape)
                for row, want in zip(y, ref):
                    self.assertLess(error(row, want), limit)

    def test_few_rows(self):
        layer = release(160, 384)
        linear = decoding(layer)
        x = torch.randn(_q4.TILE_ROWS, 384) * torch.logspace(-6, 6, _q4.TILE_ROWS)[:, None]
        ref = reference(layer, x)
        every = linear(x)
        for m in range(1, _q4.TILE_ROWS + 1):
            y = linear(x[:m])
            # A row's result does not depend on the rows beside it.
            self.assertTrue(torch.equal(y, every[:m]))
            for row, want in zip(y, ref):
                self.assertLess(error(row, want), 5e-7)

    def test_zero_and_nan_rows(self):
        layer = release(64, 256)
        x = torch.randn(8, 256)
        x[3] = 0
        x[5, 7] = float("nan")
        for linear in (product(layer), decoding(layer)):
            y = linear(x)
            self.assertTrue(torch.equal(y[3], layer.bias))
            self.assertTrue(y[5].isnan().all())
            self.assertTrue(y[torch.arange(8) != 5].isfinite().all())

    def test_norm_and_swiglu(self):
        gate, up, down = release(512, 256), release(512, 256), release(256, 512)
        block = _amx.FeedForward(SimpleNamespace(act_fn=torch.nn.SiLU()), gate, up, product(down))
        self.assertTrue(block.fused)
        norm = SimpleNamespace(weight=torch.rand(256) + 0.5, variance_epsilon=1e-6)
        block.gate_up.absorb_norm(norm)
        x = torch.randn(39, 256)
        z = x.double()
        z = norm.weight.double() * z / (z.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
        mid = torch.nn.functional.silu(reference(gate, z)) * reference(up, z)
        self.assertLess(error(block(x), reference(down, mid)), 1e-6)

    def test_sum(self):
        layer = release(768, 384)
        linear = product(layer)
        self.assertTrue(linear.sums)
        x, onto = torch.randn(3, 13, 384), torch.randn(3, 13, 768)
        for gain in (1.0, 0.5):
            want = onto + gain * linear(x)
            kept, out = onto.clone(), torch.empty(onto.shape)
            self.assertTrue(torch.equal(linear(x, _amx.Sum(kept, gain, out)), want))
            self.assertTrue(torch.equal(kept, onto))
            # In place, and without touching the memory past the last row.
            room = torch.full((40, 768), 7.0)
            y = room[:39].view(3, 13, 768)
            y.copy_(onto)
            linear(x, _amx.Sum(y, gain, y))
            self.assertTrue(torch.equal(y, want))
            self.assertTrue((room[39] == 7).all())
        with self.assertRaises(ValueError):
            linear(x, _amx.Sum(onto, 1.0, onto[:2]))


if __name__ == "__main__":
    unittest.main()
