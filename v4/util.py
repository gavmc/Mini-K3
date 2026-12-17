from config import ModelConfig

import torch

EOT_ID = 3


def check_config(cfg: ModelConfig):
    assert cfg.layers % 4 == 0, "# of layers must be divisible by 4 (3 kda + 1 mla)"
    assert cfg.d_head == cfg.d_model / cfg.heads, "d_head must = d_model / # heads"


def document_boundaries(input_ids, eot_id=EOT_ID):
    B, T = input_ids.shape[:2]

    starts = input_ids == eot_id

    if input_ids.ndim == 3:
        starts = starts.any(dim=-1)
        
    starts[:, 0] = True

    indices = starts.flatten().nonzero().flatten().int()

    cu_seqlens = torch.cat([
        indices,
        indices.new_tensor([B * T]),
    ])

    doc_ids = starts.long().cumsum(dim=1)

    return cu_seqlens, doc_ids


def document_mask(doc_ids):
    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
    return same_doc.tril().unsqueeze(1)
