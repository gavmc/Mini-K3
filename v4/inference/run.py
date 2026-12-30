import torch

from model.model import MiniK3
from config import ModelConfig


class StaticRolloutCache:
    def __init__(
        self, 
        batch_size: int, 
        max_seq_len: int, 
        model_cfg: ModelConfig,
        device="cuda",
        dtype=torch.bfloat16
    ):
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len

        num_kda = int(model_cfg.layers * 3/4)
        num_mla = int(model_cfg.layers * 1/4)

        self.kda_cache = torch.zeros((num_kda, batch_size, model_cfg.heads, model_cfg.dk, model_cfg.dv), device=device, dtype=torch.float32)
        self.q_conv_cache = torch.zeros((num_kda, batch_size, model_cfg.dk*model_cfg.heads, 4), device=device, dtype=dtype)
        self.k_conv_cache = torch.zeros((num_kda, batch_size, model_cfg.dk*model_cfg.heads, 4), device=device, dtype=dtype)
        self.v_conv_cache = torch.zeros((num_kda, batch_size, model_cfg.dv*model_cfg.heads, 4), device=device, dtype=dtype)

        self.mla_k_cache = torch.zeros((num_mla, batch_size, model_cfg.heads, max_seq_len, model_cfg.d_head), device=device, dtype=dtype)
        self.mla_v_cache = torch.zeros((num_mla, batch_size, model_cfg.heads, max_seq_len, model_cfg.d_head), device=device, dtype=dtype)

        self.cache_pos = torch.zeros(1, device=device, dtype=torch.long)
        self.positions = torch.arange(max_seq_len, device=device)

    def reset(self):
        self.kda_cache.zero_()
        self.q_conv_cache.zero_()
        self.k_conv_cache.zero_()
        self.v_conv_cache.zero_()
        self.mla_k_cache.zero_()
        self.mla_v_cache.zero_()
        self.cache_pos.zero_()


    def update_mla(self, mla_idx: int, k_new: torch.Tensor, v_new: torch.Tensor):
        k_new = k_new.to(self.mla_k_cache.dtype)
        v_new = v_new.to(self.mla_v_cache.dtype)
        self.mla_k_cache[mla_idx].index_copy_(2, self.cache_pos, k_new)
        self.mla_v_cache[mla_idx].index_copy_(2, self.cache_pos, v_new)
        return self.mla_k_cache[mla_idx], self.mla_v_cache[mla_idx]

    def get_mla_mask(self):
        return (self.positions <= self.cache_pos).view(1, 1, 1, self.max_seq_len)




@torch.no_grad
def prefill_check(model: MiniK3, prefill: torch.Tensor, data: torch.Tensor, cache: StaticRolloutCache):
    model.eval()
    chunk_out, _ = model(torch.cat([prefill, data], dim=-1))

    cache.reset()

    recurrent_out = torch.empty_like(chunk_out)
    prefill_out = model.prefill(prefill, cache)
    recurrent_out[:, 0:prefill.shape[-1]] = prefill_out

    for i in range(data.shape[-1]):
        out = model.decode_step(data[:,i:i+1], cache=cache)
        recurrent_out[0][prefill.shape[-1]+i] = out[0][-1]

    diff = torch.abs(recurrent_out - chunk_out)
    print(f"Max diff: {torch.max(diff)}")
    print(f"Mean diff: {torch.mean(diff)}")
    print(f"Argmax agrees: {torch.count_nonzero(torch.argmax(recurrent_out[:,prefill.shape[-1]:], dim=-1) == torch.argmax(chunk_out[:,prefill.shape[-1]:], dim=-1))}/{data.shape[-1]}")

model_cfg = ModelConfig()
mini = MiniK3(model_cfg).to("cuda")


prefill = torch.arange(64, 128).reshape((1, -1)).to("cuda")
data = torch.arange(0, 64).reshape((1, -1)).to("cuda")
cache = StaticRolloutCache(1, 2048, model_cfg, dtype=torch.float32)
prefill_check(mini, prefill, data, cache)



    