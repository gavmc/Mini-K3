from config import ModelConfig

import torch


def check_config(cfg: ModelConfig):
    assert cfg.layers % 4 == 0, "# of layers must be divisible by 4 (3 kda + 1 mla)"
    assert cfg.d_head == cfg.d_model / cfg.heads, "d_head must = d_model / # heads"

def document_boundaries(input_ids, eot_id=3):
    B, T = input_ids.shape

    starts = input_ids == eot_id
    starts[:, 0] = True

    indices = starts.flatten().nonzero().flatten()

    cu_seqlens = torch.cat([
        indices,
        indices.new_tensor([B * T]),
    ])

    doc_ids = starts.long().cumsum(dim=1)

    return cu_seqlens, doc_ids