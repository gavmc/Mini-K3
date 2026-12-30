import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from fla.ops.kda import fused_recurrent_kda, chunk_kda
from fla.modules.conv import ShortConvolution
import math


class KDA(nn.Module): 
    def __init__(self, d_model, dk, dv, n_head, g_min=-5):
        super().__init__()

        self.dk = dk
        self.dv = dv
        self.n_head = n_head
        self.g_min = g_min

        self.q_proj = nn.Linear(d_model, dk*n_head, bias=False)
        self.k_proj = nn.Linear(d_model, dk*n_head, bias=False)
        self.v_proj = nn.Linear(d_model, dv*n_head, bias=False)

        self.q_conv = ShortConvolution(dk*n_head, kernel_size=4)
        self.k_conv = ShortConvolution(dk*n_head, kernel_size=4)
        self.v_conv = ShortConvolution(dv*n_head, kernel_size=4)

        self.b_proj = nn.Linear(d_model, n_head, bias=False)
        self.a_proj = nn.Sequential(
            nn.Linear(d_model, dk, bias=False),
            nn.Linear(dk, dk*n_head, bias=False)
        )

        self.a_log = nn.Parameter(torch.zeros(n_head)) 

        dt = torch.exp(torch.rand(n_head * dk, dtype=torch.float32) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))

        inv_dt = dt + torch.log(-torch.expm1(-dt))

        self.dt_bias = nn.Parameter(inv_dt)

        self.a_log._no_weight_decay = True
        self.dt_bias._no_weight_decay = True

        self.o_norm = nn.RMSNorm(dv)
        self.g_proj = nn.Linear(d_model, dv*n_head, bias=False)
        self.o_proj = nn.Linear(dv*n_head, d_model, bias=False)

    def forward(
        self, x,
        initial_state=None,
        conv_state=None,
        use_cache=False,
        cu_seqlens=None,
    ):
        
        B, T, _ = x.shape

        if cu_seqlens is not None:
            x = x.reshape(1, B * T, -1)

        batch, length, _ = x.shape

        if conv_state is None:
            conv_state = (None, None, None)

        q, q_state = self.q_conv(self.q_proj(x), cache=conv_state[0], output_final_state=use_cache, cu_seqlens=cu_seqlens)
        k, k_state = self.k_conv(self.k_proj(x), cache=conv_state[1], output_final_state=use_cache, cu_seqlens=cu_seqlens)
        v, v_state = self.v_conv(self.v_proj(x), cache=conv_state[2], output_final_state=use_cache, cu_seqlens=cu_seqlens)

        q = q.reshape(batch, length, self.n_head, self.dk)
        k = k.reshape(batch, length, self.n_head, self.dk)
        v = v.reshape(batch, length, self.n_head, self.dv)

        beta = self.b_proj(x).sigmoid()

        z = self.a_proj(x).reshape(batch, length, self.n_head, self.dk)

        gate_input = z.float() + self.dt_bias.float().reshape(1, 1, self.n_head, self.dk)
        g = self.g_min * torch.sigmoid(self.a_log.float().exp()[None, None, :, None] * gate_input)

        decode = not self.training and not torch.is_grad_enabled() and T == 1

        fn = fused_recurrent_kda if decode else chunk_kda

        output, final_state = fn(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=use_cache,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens,
        )

        output_gate = self.g_proj(x).reshape(batch, length, self.n_head, self.dv)
        output = self.o_norm(output) * output_gate.sigmoid()

        output = output.reshape(B, T, self.n_head * self.dv)
        output = self.o_proj(output)

        final_conv_state = (q_state, k_state, v_state) if use_cache else None

        return output, final_state, final_conv_state

    def prefill(self, x, kda_cache, q_cache, k_cache, v_cache, start=True):
        batch, length, _ = x.shape

        q, q_state = self.q_conv(self.q_proj(x), cache=None if start else q_cache[:batch], output_final_state=True)
        k, k_state = self.k_conv(self.k_proj(x), cache=None if start else k_cache[:batch], output_final_state=True)
        v, v_state = self.v_conv(self.v_proj(x), cache=None if start else v_cache[:batch], output_final_state=True)

        q = q.reshape(batch, length, self.n_head, self.dk)
        k = k.reshape(batch, length, self.n_head, self.dk)
        v = v.reshape(batch, length, self.n_head, self.dv)

        beta = self.b_proj(x).sigmoid()
        z = self.a_proj(x).reshape(batch, length, self.n_head, self.dk)

        gate_input = z.float() + self.dt_bias.float().reshape(1, 1, self.n_head, self.dk)
        g = self.g_min * torch.sigmoid(self.a_log.float().exp()[None, None, :, None] * gate_input)

        output, state = chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=None if start else kda_cache[:batch],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

        kda_cache[:batch].copy_(state)
        q_cache[:batch].copy_(q_state)
        k_cache[:batch].copy_(k_state)
        v_cache[:batch].copy_(v_state)

        output_gate = self.g_proj(x).reshape(batch, length, self.n_head, self.dv)
        output = self.o_norm(output) * output_gate.sigmoid()

        output = output.reshape(batch, length, self.n_head * self.dv)
        output = self.o_proj(output)

        return output

    def decode_step(self, x, kda_cache, q_cache, k_cache, v_cache):
        batch, length, _ = x.shape

        q, q_state = self.q_conv(self.q_proj(x), cache=q_cache, output_final_state=True)
        k, k_state = self.k_conv(self.k_proj(x), cache=k_cache, output_final_state=True)
        v, v_state = self.v_conv(self.v_proj(x), cache=v_cache, output_final_state=True)

        q = q.reshape(batch, length, self.n_head, self.dk)
        k = k.reshape(batch, length, self.n_head, self.dk)
        v = v.reshape(batch, length, self.n_head, self.dv)

        beta = self.b_proj(x).sigmoid()
        z = self.a_proj(x).reshape(batch, length, self.n_head, self.dk)

        gate_input = z.float() + self.dt_bias.float().reshape(1, 1, self.n_head, self.dk)
        g = self.g_min * torch.sigmoid(self.a_log.float().exp()[None, None, :, None] * gate_input)

        output, state = fused_recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=kda_cache,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

        kda_cache[:batch].copy_(state)
        q_cache[:batch].copy_(q_state)
        k_cache[:batch].copy_(k_state)
        v_cache[:batch].copy_(v_state)

        output_gate = self.g_proj(x).reshape(batch, length, self.n_head, self.dv)
        output = self.o_norm(output) * output_gate.sigmoid()

        output = output.reshape(batch, length, self.n_head * self.dv)
        output = self.o_proj(output)

        return output


class MLA(nn.Module):
    def __init__(self, d_model, d_c, n_head, d_head):
        super().__init__()

        self.d_model = d_model
        self.d_c = d_c
        self.d_head = d_head
        self.n_head = n_head
        self.width = n_head * d_head

        self.q_norm = nn.RMSNorm(d_head)
        self.k_norm = nn.RMSNorm(d_head)

        self.q_proj = nn.Linear(d_model, self.width, bias=False)

        self.c_proj = nn.Linear(d_model, d_c, bias=False)
        self.c_norm = nn.RMSNorm(d_c)

        self.k_proj = nn.Linear(d_c, self.width, bias=False)
        self.v_proj = nn.Linear(d_c, self.width, bias=False)

        self.g_proj = nn.Linear(d_model, self.width, bias=False)
        self.o_proj = nn.Linear(self.width, d_model, bias=True)

    def forward(self, x, latent_cache=None, use_cache=False, attn_mask=None):
        B, T, _ = x.shape
        H, D = self.n_head, self.d_head

        c_new = self.c_norm(self.c_proj(x))

        past_len = 0

        if latent_cache is not None:
            past_len = latent_cache.shape[1]
            c_all = torch.cat((latent_cache, c_new), dim=1)
        else:
            c_all = c_new

        total_len = c_all.shape[1]

        q = self.q_proj(x).reshape(B, T, H, D).transpose(1, 2)
        k = self.k_proj(c_all).reshape(B, total_len, H, D).transpose(1, 2)
        v = self.v_proj(c_all).reshape(B, total_len, H, D).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        if attn_mask is not None:
            output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                is_causal=False,
                dropout_p=0.0,
            )

        elif past_len == 0:
            output = F.scaled_dot_product_attention(
                q, k, v,
                is_causal=True,
                dropout_p=0.0,
            )

        elif T == 1:
            output = F.scaled_dot_product_attention(
                q, k, v,
                is_causal=False,
                dropout_p=0.0,
            )

        else:
            query_positions = (past_len + torch.arange(T, device=x.device))
            key_positions = torch.arange(total_len, device=x.device)

            causal_mask = (key_positions[None, :] <= query_positions[:, None])

            output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=causal_mask,
                is_causal=False,
                dropout_p=0.0,
            )

        output = output.transpose(1, 2).reshape(B, T, self.width)

        output_gate = self.g_proj(x).sigmoid()
        output = self.o_proj(output * output_gate)

        final_cache = c_all if use_cache else None

        return output, final_cache

    def prefill(self, x, mla_k_cache, mla_v_cache):
        B, T, _ = x.shape

        c = self.c_norm(self.c_proj(x))
        q = self.q_proj(x).reshape(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = self.k_proj(c).reshape(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = self.v_proj(c).reshape(B, T, self.n_head, self.d_head).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        output = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        output = output.transpose(1, 2).reshape(B, T, self.width) 
        output_gate = self.g_proj(x).sigmoid()
        output = self.o_proj(output * output_gate)

        mla_k_cache[:B, :, :T].copy_(k)
        mla_v_cache[:B, :, :T].copy_(v)

        return output

    def decode_step(self, x, mla_idx: int, cache, attn_mask):
        B, T, _ = x.shape

        c = self.c_norm(self.c_proj(x))
        q = self.q_norm(self.q_proj(x).reshape(B, 1, self.n_head, self.d_head).transpose(1, 2))
        k = self.k_norm(self.k_proj(c).reshape(B, 1, self.n_head, self.d_head).transpose(1, 2))
        v = self.v_proj(c).reshape(B, 1, self.n_head, self.d_head).transpose(1, 2)

        k_all, v_all = cache.update_mla(mla_idx, k, v)

        output = F.scaled_dot_product_attention(
            q, k_all, v_all,
            attn_mask=attn_mask,
            is_causal=False,
        )
        output = output.transpose(1, 2).reshape(B, 1, self.width)
        output = self.o_proj(output * self.g_proj(x).sigmoid())
        return output


class MoE(nn.Module):
    def __init__(self):
        super().__init__()
        pass

    def forward(self):
        pass


class FFN(nn.Module):
    def __init__(self, d_model, d_hidden):
        super().__init__()
        self.gate = nn.Linear(d_model, d_hidden, bias=False)
        self.up = nn.Linear(d_model, d_hidden, bias=False)
        self.down = nn.Linear(d_hidden, d_model, bias=True)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))



class Block(nn.Module):
    def __init__(self, cfg, checkpoint=None):
        super().__init__()

        self.checkpoint = {} if checkpoint is None else checkpoint

        self.attns = nn.ModuleList([
            KDA(cfg.d_model, cfg.dk, cfg.dv, cfg.heads, cfg.g_min),
            KDA(cfg.d_model, cfg.dk, cfg.dv, cfg.heads, cfg.g_min),
            KDA(cfg.d_model, cfg.dk, cfg.dv, cfg.heads, cfg.g_min),
            MLA(cfg.d_model, cfg.dc, cfg.heads, cfg.d_head),
        ])

        self.ffns = nn.ModuleList([FFN(cfg.d_model, cfg.d_ffn) for _ in range(4)])

        self.attn_norms = nn.ModuleList([nn.RMSNorm(cfg.d_model) for _ in range(4)])

        self.ffn_norms = nn.ModuleList([nn.RMSNorm(cfg.d_model) for _ in range(4)])

    def forward(self, x, cache=None, use_cache=False, cu_seqlens=None, attn_mask=None):
        can_checkpoint = self.training and torch.is_grad_enabled() and cache is None and not use_cache

        if cache is None:
            cache = [None, None, None, None]

        new_cache = []

        for i in range(4):
            attn_input = self.attn_norms[i](x)

            if i < 3:
                state, conv_state = cache[i] if cache[i] is not None else (None, None)

                if can_checkpoint and self.checkpoint.get("kda_attn", False):
                    mixed, state, conv_state = checkpoint(
                        self.attns[i], 
                        attn_input,
                        initial_state=state,
                        conv_state=conv_state,
                        cu_seqlens=cu_seqlens,
                        use_cache=use_cache,
                        use_reentrant=False
                    )
                else:
                    mixed, state, conv_state = self.attns[i](
                        attn_input,
                        initial_state=state,
                        conv_state=conv_state,
                        cu_seqlens=cu_seqlens,
                        use_cache=use_cache,
                    )

                new_cache.append((state, conv_state) if use_cache else None)
            else:
                if can_checkpoint and self.checkpoint.get("mla_attn", False):
                    mixed, latent_cache = checkpoint(
                        self.attns[i],
                        attn_input,
                        latent_cache=cache[i],
                        attn_mask=attn_mask,
                        use_cache=use_cache,
                        use_reentrant=False,
                    )
                else:
                    mixed, latent_cache = self.attns[i](
                        attn_input,
                        latent_cache=cache[i],
                        attn_mask=attn_mask,
                        use_cache=use_cache,
                    )

                new_cache.append(latent_cache)

            x = x + mixed
            if can_checkpoint and self.checkpoint.get("ffn", False):
                x = x + checkpoint(self.ffns[i], checkpoint(self.ffn_norms[i], x, use_reentrant=False), use_reentrant=False)
            else:
                x = x + self.ffns[i](self.ffn_norms[i](x))

        return x, new_cache if use_cache else None

    def prefill(self, x, cache, num):
        mla_k_cache = cache.mla_k_cache[num]
        mla_v_cache = cache.mla_v_cache[num]

        for i in range(3):
            kda_idx = num * 3 + i
            x = x + self.attns[i].prefill(
                self.attn_norms[i](x),
                cache.kda_cache[kda_idx],
                cache.q_conv_cache[kda_idx],
                cache.k_conv_cache[kda_idx],
                cache.v_conv_cache[kda_idx],
            )
            x = x + self.ffns[i](self.ffn_norms[i](x))

        x = x + self.attns[3].prefill(self.attn_norms[3](x), mla_k_cache, mla_v_cache)
        x = x + self.ffns[3](self.ffn_norms[3](x))

        return x

    def decode_step(self, x, cache, num, attn_mask):

        for i in range(3):
            kda_idx = num * 3 + i
            x = x + self.attns[i].decode_step(
                self.attn_norms[i](x),
                cache.kda_cache[kda_idx],
                cache.q_conv_cache[kda_idx],
                cache.k_conv_cache[kda_idx],
                cache.v_conv_cache[kda_idx],
            )
            x = x + self.ffns[i](self.ffn_norms[i](x))

        x = x + self.attns[3].decode_step(self.attn_norms[3](x), num, cache, attn_mask)
        x = x + self.ffns[3](self.ffn_norms[3](x))

        return x



