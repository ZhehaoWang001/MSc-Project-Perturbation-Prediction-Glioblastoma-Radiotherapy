"""Checks for the attention statistic and the native forward contract."""

import unittest
import warnings

import numpy as np
import torch
from torch import nn

from .attention import AttentionTap


class EncoderModel(nn.Module):
    def __init__(self, *, norm_first=False, enable_nested_tensor=False):
        super().__init__()
        layer = nn.TransformerEncoderLayer(8, 2, 12, dropout=0.2, batch_first=True, norm_first=norm_first)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="enable_nested_tensor is True")
            self.transformer_encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=enable_nested_tensor)

    def forward(self, sequence, padding_mask=None, mask=None):
        return self.transformer_encoder(sequence, mask=mask, src_key_padding_mask=padding_mask)


class TestAttentionTap(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.sequence = torch.randn(2, 5, 8)

    @torch.inference_mode()
    def test_dense_blocks_match_native_attention(self):
        for pre_norm in (False, True):
            with self.subTest(pre_norm=pre_norm):
                self.check_dense_blocks(pre_norm)

    def check_dense_blocks(self, pre_norm):
        model = EncoderModel(norm_first=pre_norm).eval()
        layer = model.transformer_encoder.layers[0]
        queries = [3, 0, 2]
        padding = torch.tensor([[False, True, False, False, False], [False] * 5])
        # Add a distinct masked query/key pair for each batch/head.
        mask = torch.zeros(4, 5, 5, dtype=torch.bool)
        mask[0, 0, 3] = True
        mask[3, 3, 0] = True
        source = layer.norm1(self.sequence) if pre_norm else self.sequence
        _, expected = layer.self_attn(
            source, source, source, key_padding_mask=padding, attn_mask=mask,
            need_weights=True, average_attn_weights=False,
        )

        blocks = []
        def capture(index, positions, weights):
            blocks.append((index, positions.tolist(), weights))

        baseline = model(self.sequence, padding, mask)
        with AttentionTap(model, [0, 1], queries, 2, capture) as tap:
            instrumented = model(self.sequence, padding, mask)
            tap.verify()
        torch.testing.assert_close(instrumented, baseline)
        self.assertEqual([(i, p) for i, p, _ in blocks], [(0, [3, 0]), (0, [2]), (1, [3, 0]), (1, [2])])
        actual = torch.cat([weights for i, _, weights in blocks if i == 0], dim=2)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected[:, :, queries, :])
        torch.testing.assert_close(actual.sum(dim=-1), torch.ones_like(actual[..., 0]))
        self.assertTrue((actual[0, :, :, 1] == 0).all())
        # A column may receive more attention than another. The old statistic
        # always gave the same sum for every complete column.
        incoming = actual[1, 0].sum(dim=0)
        self.assertGreater((incoming.max() - incoming.min()).item(), 0.05)

    @torch.inference_mode()
    def test_nested_padding_keeps_the_native_gene_axis(self):
        model = EncoderModel(enable_nested_tensor=True).eval()
        padding = torch.tensor([[False, False, True, True, True], [False, False, False, False, True]])
        queries = np.array([0, 1])
        captured = []
        def capture(index, positions, weights):
            captured.append(weights)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The PyTorch API of nested tensors")
            baseline = model(self.sequence, padding)
            with AttentionTap(model, [0], queries, 2, capture) as tap:
                instrumented = model(self.sequence, padding)
                tap.verify()
        torch.testing.assert_close(instrumented, baseline)
        self.assertEqual(tuple(captured[0].shape), (2, 2, 2, 5))
        self.assertTrue((captured[0][0, :, :, 2:] == 0).all())
        self.assertTrue((captured[0][1, :, :, 4:] == 0).all())
        torch.testing.assert_close(captured[0].sum(dim=-1), torch.ones(2, 2, 2))

    @torch.inference_mode()
    def test_exception_removes_the_tap(self):
        model = EncoderModel().eval()
        def capture(index, positions, weights):
            raise RuntimeError("callback failed")

        with self.assertRaisesRegex(RuntimeError, "callback failed"):
            with AttentionTap(model, [0], [0], 1, capture):
                model(self.sequence)
        self.assertTrue(torch.isfinite(model(self.sequence)).all())


if __name__ == "__main__":
    unittest.main()
