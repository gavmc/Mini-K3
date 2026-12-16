from torch import nn
import torch
import math
from kernels.fused_ce import fused_linear_cross_entropy_loss

from config import ModelConfig
from model.layers import Block
from util import check_config

class MiniK3(nn.Module):
    def __init__(self, cfg: ModelConfig, checkpoint=None):
        super().__init__()
        check_config(cfg)

        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)

        self.checkpoint = dict(checkpoint or {})
        self.blocks = nn.ModuleList([
            Block(cfg, checkpoint=self.checkpoint) for _ in range(cfg.layers // 4)
        ])
        self.final_norm = nn.RMSNorm(cfg.d_model)

        self.output = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.output.weight = self.embedding.weight

        self.init_weights(cfg)

    @torch.no_grad
    def init_weights(self, cfg, init_std=0.02):
        initialized = set()

        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)) and id(module.weight) not in initialized:
                nn.init.normal_(module.weight, mean=0.0, std=init_std)
                initialized.add(id(module.weight))

                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)

        residual_std = init_std / math.sqrt(2 * cfg.layers)

        for block in self.blocks:
            for attention in block.attns:
                nn.init.normal_(attention.o_proj.weight, mean=0.0, std=residual_std)

            for ffn in block.ffns:
                nn.init.normal_(ffn.down.weight, mean=0.0, std=residual_std)

    def forward(self, input_ids, targets=None, cache=None, use_cache=False, tst=False):

        if tst:
            x = self.embedding(input_ids).float().mean(axis=-2)
        else:
            x = self.embedding(input_ids)


        if cache is None:
            cache = [None] * len(self.blocks)

        new_cache = []

        for i, block in enumerate(self.blocks):
            x, block_cache = block(
                x,
                cache=cache[i],
                use_cache=use_cache,
            )
            new_cache.append(block_cache)

        x = self.final_norm(x)

        if targets is not None:
            h = x.reshape(-1, x.shape[-1])
            if not tst:
                return fused_linear_cross_entropy_loss(
                    x=h,
                    target=targets.reshape(-1),
                    weight=self.output.weight,
                    bias=self.output.bias,
                    ignore_index=-100,
                    reduction="mean",
                    z_loss_coeff=1e-4,
                )
            
            t = targets.reshape(-1, targets.shape[-1])
            loss, z_loss = fused_linear_cross_entropy_loss(
                x=h,
                target=t[:, 0],
                weight=self.output.weight,
                bias=self.output.bias,
                ignore_index=-100,
                reduction="mean",
                z_loss_coeff=1e-4,
            )

            w_rows = self.output.weight[t]
            z_t = torch.einsum("nd,nsd->ns", h.float(), w_rows.float())
            correction = (z_t[:, 0] - z_t.mean(dim=-1)).mean()

            return loss + correction, z_loss

        logits = self.output(x)

        return logits, new_cache if use_cache else None
