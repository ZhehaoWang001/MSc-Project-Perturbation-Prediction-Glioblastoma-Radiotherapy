"""Extract attention from the actual input of a native PyTorch encoder layer."""

from collections import Counter
from functools import partial
from math import sqrt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _mask_scores(scores, mask):
    if mask.dtype == torch.bool:
        return scores.masked_fill(mask, float("-inf"))
    if mask.is_floating_point():
        return scores + mask.float()
    raise TypeError(f"Unsupported attention mask dtype {mask.dtype}")


class AttentionTap:
    """Observe native encoder inputs without replacing the model's forward.

    ``callback(layer_index, query_positions, weights)`` receives original NumPy
    query indices and a float32 tensor in [batch, head, query, native key] order.
    Each query block is normalised over the complete native key sequence. Call
    ``verify()`` after each model forward to check and reset the capture counts.
    """

    def __init__(self, model, layers, query_positions, block_size, callback):
        self.model = model
        self.encoder = model.transformer_encoder
        self.layers = tuple(layers)
        if not self.layers or len(set(self.layers)) != len(self.layers):
            raise ValueError("Select one or more unique attention layers")
        for index in self.layers:
            if not 0 <= index < len(self.encoder.layers):
                raise ValueError(f"Layer {index} is outside the model encoder")
            layer = self.encoder.layers[index]
            if type(layer) is not nn.TransformerEncoderLayer:
                raise TypeError("AttentionTap requires native PyTorch TransformerEncoderLayer")
            attention = layer.self_attn
            if attention.in_proj_weight is None or attention.bias_k is not None:
                raise TypeError("AttentionTap requires packed self-attention projections without appended keys")
            if attention.bias_v is not None or attention.add_zero_attn or not attention.batch_first:
                raise TypeError("AttentionTap requires batch-first self-attention without appended keys")

        self.query_positions = np.array(query_positions, copy=True)
        if self.query_positions.ndim != 1 or not self.query_positions.size:
            raise ValueError("Query positions must be a nonempty vector")
        if not np.issubdtype(self.query_positions.dtype, np.integer):
            raise ValueError("Query positions must be integers")
        self.query_positions = self.query_positions.astype(np.int64, copy=False)
        if self.query_positions.min() < 0 or len(np.unique(self.query_positions)) != len(self.query_positions):
            raise ValueError("Query positions must be nonnegative and unique")
        self.query_positions.flags.writeable = False
        if block_size < 1:
            raise ValueError("Query block size must be positive")
        self.block_size = block_size
        self.callback = callback
        self._hooks = []
        self._seen = Counter()
        self._encoder_calls = 0
        self._native_shape = None

    def __enter__(self):
        if self._hooks:
            raise RuntimeError("AttentionTap is already active")
        if self.model.training:
            raise ValueError("Use model.eval() before measuring attention")
        try:
            self._hooks.append(self.encoder.register_forward_pre_hook(self._capture_encoder, with_kwargs=True))
            for index in self.layers:
                layer = self.encoder.layers[index]
                hook = layer.register_forward_pre_hook(partial(self._capture_layer, index), with_kwargs=True)
                self._hooks.append(hook)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._seen.clear()
        self._encoder_calls = 0
        self._native_shape = None

    def verify(self):
        expected = Counter(self.layers)
        if self._encoder_calls != 1 or self._seen != expected:
            raise RuntimeError(
                f"Expected one encoder call and layer captures {dict(expected)}, "
                f"got {self._encoder_calls} encoder calls and captures {dict(self._seen)}"
            )
        self._seen.clear()
        self._encoder_calls = 0
        self._native_shape = None

    def _capture_encoder(self, module, args, kwargs):
        source = args[0] if args else kwargs["src"]
        if source.is_nested or source.ndim != 3:
            raise ValueError("Expected dense encoder input in [batch, token, embedding] order")
        if self.query_positions.max() >= source.shape[1]:
            raise ValueError("Query positions exceed the native input sequence")
        self._native_shape = source.shape
        self._encoder_calls += 1

    @torch.no_grad()
    def _capture_layer(self, index, layer, args, kwargs):
        source = args[0] if args else kwargs["src"]
        attn_mask = args[1] if len(args) > 1 else kwargs.get("src_mask")
        padding_mask = args[2] if len(args) > 2 else kwargs.get("src_key_padding_mask")
        causal = args[3] if len(args) > 3 else kwargs.get("is_causal", False)
        if causal:
            raise ValueError("Myriad models use noncausal self-attention")
        if self._native_shape is None:
            raise RuntimeError("Attention layer ran without the native encoder input capture")

        # PyTorch may strip left-aligned padding before calling encoder layers.
        # Reconstruct the original native key axis without modifying its forward.
        nested_padding = None
        if source.is_nested:
            bsz, length, _ = self._native_shape
            lengths = torch.tensor([row.shape[0] for row in source.unbind()], device=source.device)
            if lengths.numel() != bsz or (lengths == 0).any():
                raise ValueError("Nested attention requires one nonempty sequence per nucleus")
            nested_padding = torch.arange(length, device=source.device)[None] >= lengths[:, None]
            if padding_mask is not None:
                raise ValueError("Unexpected explicit padding mask on nested encoder input")
            padding_mask = nested_padding
            source = source.to_padded_tensor(0.0, self._native_shape)
        if source.shape != self._native_shape:
            raise ValueError("Attention layer shape differs from the native encoder input")

        # In pre-norm encoders this is the input actually used by self-attention.
        if layer.norm_first:
            source = layer.norm1(source)
        attention = layer.self_attn
        bsz, length, width = source.shape
        heads = attention.num_heads
        head_dim = width // heads
        weight = attention.in_proj_weight[: 2 * width]
        bias = attention.in_proj_bias
        if bias is not None:
            bias = bias[: 2 * width].float()

        with torch.autocast(device_type=source.device.type, enabled=False):
            qk = F.linear(source.float(), weight.float(), bias)
            q, k = qk.reshape(bsz, length, 2, heads, head_dim).unbind(dim=2)
            q = q.transpose(1, 2)
            kt = k.permute(0, 2, 3, 1)

            for start in range(0, len(self.query_positions), self.block_size):
                block = self.query_positions[start : start + self.block_size]
                positions = torch.tensor(block, device=source.device)
                scores = (q.index_select(2, positions) @ kt) / sqrt(head_dim)
                if padding_mask is not None:
                    if padding_mask.shape != (bsz, length):
                        raise ValueError("Native key padding mask does not match the attention shape")
                    scores = _mask_scores(scores, padding_mask[:, None, None, :])
                if attn_mask is not None:
                    if attn_mask.shape == (length, length):
                        block_mask = attn_mask.index_select(-2, positions)
                    elif attn_mask.shape == (bsz * heads, length, length):
                        block_mask = attn_mask.index_select(-2, positions).reshape(bsz, heads, len(block), length)
                    else:
                        raise ValueError("Native attention mask does not match the attention shape")
                    scores = _mask_scores(scores, block_mask)

                weights = torch.softmax(scores, dim=-1)
                if nested_padding is not None:
                    dropped_queries = nested_padding.index_select(1, positions)
                    weights = weights.masked_fill(dropped_queries[:, None, :, None], 0)
                if not torch.isfinite(weights).all():
                    raise FloatingPointError(f"Layer {index} produced non-finite weights or a fully masked query")
                self.callback(index, block, weights)

        self._seen[index] += 1
