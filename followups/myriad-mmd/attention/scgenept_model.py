"""Checkpoint-compatible inference for the exported Myriad GO-all scGenePT runs.

Source: czi-ai/scGenePT models/scGenePT.py, archived in the project under
output/myriad_foundation_model_analysis/embedding/source_reference/scGenePT.py
(SHA256 696c2a2be4669938bf6d52072270906fc470bc1819863baa6ee96723b19eed63).
Only the expression-prediction path of scgenept_go_all_gpt_concat and the
modules present in its checkpoint are represented here.
"""
from __future__ import annotations

import torch
from torch import nn


class _GeneEncoder(nn.Module):
    def __init__(self, vocab_size: int, width: int, pad_id: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=pad_id)
        self.enc_norm = nn.LayerNorm(width)

    def forward(self, gene_ids: torch.Tensor) -> torch.Tensor:
        return self.enc_norm(self.embedding(gene_ids))


class _GOEncoder(nn.Module):
    def __init__(self, lookup: torch.Tensor, width: int, pad_id: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(lookup, freeze=False, padding_idx=pad_id)
        self.fc = nn.Linear(lookup.shape[1], width)
        self.enc_norm = nn.LayerNorm(width)

    def forward(self, gene_ids: torch.Tensor) -> torch.Tensor:
        return self.enc_norm(self.fc(self.embedding(gene_ids).float()))


class _ClassificationDecoder(nn.Module):
    """Checkpoint modules for the auxiliary classification head."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self._decoder = nn.ModuleList(
            [nn.Linear(width, width), nn.ReLU(), nn.LayerNorm(width),
             nn.Linear(width, width), nn.ReLU(), nn.LayerNorm(width)]
        )
        self.out_layer = nn.Linear(width, 1)


class GOAllScGenePT(nn.Module):
    """The Myriad 12-layer, eight-head, GO-all inference architecture."""

    def __init__(self, go_lookup: torch.Tensor, pad_id: int) -> None:
        super().__init__()
        from scgpt.model.model import ContinuousValueEncoder, ExprDecoder

        width = 512
        self.encoder = _GeneEncoder(go_lookup.shape[0], width, pad_id)
        self.value_encoder = ContinuousValueEncoder(width, 0.0)
        self.gopt_encoder_f = _GOEncoder(go_lookup, width, pad_id)
        self.pert_encoder = nn.Embedding(3, width, padding_idx=2)
        self.ln = nn.LayerNorm(width)
        layer = nn.TransformerEncoderLayer(width, 8, width, 0.0, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(layer, 12)
        self.decoder = ExprDecoder(width, explicit_zero_prob=False)
        self.cls_decoder = _ClassificationDecoder(width)

    def forward(
        self,
        gene_ids: torch.Tensor,
        values: torch.Tensor,
        flags: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        embeddings = self.encoder(gene_ids)
        embeddings = embeddings + self.value_encoder(values)
        embeddings = embeddings + self.gopt_encoder_f(gene_ids)
        embeddings = embeddings + self.pert_encoder(flags)
        embeddings = self.ln(embeddings.float())
        encoded = self.transformer_encoder(embeddings, src_key_padding_mask=src_key_padding_mask)
        return {"mlm_output": self.decoder(encoded)["pred"]}
