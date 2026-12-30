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

    def fork(self, prompt_len: int):
        if self.batch_size == 1:
            return
        
        self.kda_state[:, 1:].copy_(self.kda_state[:, :1].expand(-1, self.batch_size - 1, -1, -1, -1))
        self.conv_state[:, 1:].copy_(self.conv_state[:, :1].expand(-1, self.batch_size - 1, -1, -1))

        self.k_cache[:, 1:, :, :prompt_len].copy(self.k_cache[:, :1, :, :prompt_len].expand(-1, self.batch_size - 1, -1, -1, -1))
        self.v_cache[:, 1:, :, :prompt_len].copy_(self.v_cache[:, :1, :, :prompt_len].expand(-1, self.batch_size - 1, -1, -1, -1))
        
        self.cache_pos.fill_(prompt_len)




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


def benchmark_decode(
    model: MiniK3,
    model_cfg: ModelConfig,
    batch_size: int,
    prompt_len: int = 64,
    decode_steps: int = 128,
    max_seq_len: int = 2048,
):
    model.eval()
    cache = StaticRolloutCache(batch_size, max_seq_len, model_cfg)
    prefill_ids = torch.randint(0, model_cfg.vocab_size, (batch_size, prompt_len), device="cuda")
    decode_ids = torch.randint(0, model_cfg.vocab_size, (batch_size, decode_steps), device="cuda")

    cache.reset()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        _ = model.prefill(prefill_ids, cache)
        torch.cuda.synchronize()

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        eager_last = None

        start_ev.record()
        for t in range(decode_steps):
            eager_last = model.decode_step(decode_ids[:, t:t+1], cache)

        end_ev.record()
        torch.cuda.synchronize()
        eager_ms = start_ev.elapsed_time(end_ev)

    static_input = torch.zeros((batch_size, 1), dtype=torch.long, device="cuda")
    cache.reset()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())

    with torch.cuda.stream(s), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        _ = model.prefill(prefill_ids, cache)

        for _ in range(3):
            _ = model.decode_step(static_input, cache)

    torch.cuda.current_stream().wait_stream(s)

    cache.reset()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        _ = model.prefill(prefill_ids, cache)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        static_logits = model.decode_step(static_input, cache)

    cache.reset()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        _ = model.prefill(prefill_ids, cache)

    torch.cuda.synchronize()
    start_ev.record()

    for t in range(decode_steps):
        static_input.copy_(decode_ids[:, t:t+1])
        graph.replay()
        
    end_ev.record()
    torch.cuda.synchronize()
    graph_ms = start_ev.elapsed_time(end_ev)

    max_diff = (static_logits - eager_last).abs().max().item()
    eager_tps = (batch_size * decode_steps) / (eager_ms / 1000.0)
    graph_tps = (batch_size * decode_steps) / (graph_ms / 1000.0)

    print(f"B={batch_size:2d} | max_diff={max_diff:.6f} | "
          f"Eager: {eager_ms/decode_steps:.2f} ms/step ({eager_tps:,.0f} tok/s) | "
          f"Graph: {graph_ms/decode_steps:.2f} ms/step ({graph_tps:,.0f} tok/s) | "
          f"Speedup: {eager_ms/graph_ms:.2f}x")


if __name__ == "__main__":
    model_cfg = ModelConfig()
    mini = MiniK3(model_cfg).to("cuda", dtype=torch.bfloat16)
    for b in [1, 16, 32, 64, 128]:
        benchmark_decode(mini, model_cfg, batch_size=b)