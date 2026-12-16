import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class JointTests(unittest.TestCase):
    def test_tail_tiles_match_separate(self):
        from engine.flash import attention, packed_attention

        if not torch.cuda.is_bf16_supported(including_emulation=False):
            self.skipTest("Native BF16 required")
        torch.manual_seed(702)
        for t in (1, 2, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1024, 1025):
            with self.subTest(length=t), torch.cuda.stream(torch.cuda.Stream()):
                x = torch.randn(
                    2, t, 3, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
                )
                actual = packed_attention(x)
                ref = attention(*(p.transpose(1, 2).contiguous() for p in x.unbind(2))).transpose(
                    1, 2
                )
                dy = torch.randn(2, 4, t, 32, device="cuda", dtype=x.dtype).transpose(1, 2)
                (a,) = torch.autograd.grad(actual, x, dy)
                (b,) = torch.autograd.grad(ref, x, dy)
                torch.testing.assert_close(actual, ref, rtol=0, atol=0)
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_padded_offset_limit(self):
        from engine.flash import _supported

        # No multi-gigabyte allocation. Validate the host guard's integer arithmetic.
        class Large:
            is_cuda = True
            shape = (1, 2796197, 3, 8, 32)
            ndim = 5
            dtype = torch.bfloat16

            def numel(self):
                import math

                return math.prod(self.shape)

            def is_contiguous(self):
                return True

            def is_neg(self):
                return False

        x = Large()
        self.assertLess(x.numel(), 2**31 - 4096)
        self.assertFalse(_supported(x, 8))
        x.shape = (1, 2796160, 3, 8, 32)
        self.assertTrue(_supported(x, 8))

    def test_prefix_and_writers(self):
        """Differentiate a single prefix through one head and one batch."""
        from engine.flash import packed_attention

        if not torch.cuda.is_bf16_supported(including_emulation=False):
            self.skipTest("Native BF16 required")
        torch.manual_seed(703)
        for length in (65, 129, 513):
            x = torch.randn(2, length, 3, 4, 32, device="cuda", dtype=torch.bfloat16)
            for prefix in (1, 63, 64, 65, length - 1):
                with self.subTest(length=length, prefix=prefix):
                    data = x.clone().requires_grad_()
                    y = packed_attention(data)
                    grad = torch.zeros_like(y)
                    grad[1, :prefix, 2] = torch.randn_like(grad[1, :prefix, 2])
                    (dx,) = torch.autograd.grad(y, data, grad)
                    # Perturb every input outside the active batch/head/prefix.
                    changed = torch.randn_like(x) * 3
                    changed[1, :prefix, :, 2] = x[1, :prefix, :, 2]
                    changed.requires_grad_()
                    z = packed_attention(changed)
                    (dz,) = torch.autograd.grad(z, changed, grad)
                    self.assertTrue(torch.equal(y[1, :prefix, 2], z[1, :prefix, 2]))
                    self.assertTrue(torch.equal(dx, dz))
                    self.assertGreater(dx[1, :prefix, 2, 2].abs().sum().item(), 0)
                    dx[1, :prefix, :, 2] = 0
                    self.assertEqual(torch.count_nonzero(dx).item(), 0)
