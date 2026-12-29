import argparse
import json
import os
from pathlib import Path

import lm_eval
from lm_eval.api.model import TemplateLM
from lm_eval.tasks import TaskManager
from lm_eval.utils import make_table
from tqdm import tqdm
import torch
import torch.nn.functional as F

from chat import load_model, sample_next_token, think_prefix
from tests.pretrain.benchmark import MiniK3LM


DEFAULT_TASKS = ["ifeval"]
PAD_ID = 2


def strip_thinking(text, think_open="<think>", think_close="</think>", starts_in_think=False):
    if think_close in text:
        visible = text.split(think_close, 1)[1]
        if visible.startswith("\n"):
            visible = visible[1:]
        return visible, False
    if starts_in_think or think_open in text:
        return "", True
    return text, False


def truncate_at_until(text, until):
    earliest = len(text)
    hit = False
    for stop in until:
        if not stop:
            continue
        idx = text.find(stop)
        if idx != -1 and idx < earliest:
            earliest = idx
            hit = True
    return text[:earliest], hit


def collate_caches(caches, lengths, device):
    B = len(caches)
    max_len = max(lengths)
    num_blocks = len(caches[0])
    batched = []

    for blk in range(num_blocks):
        block_cache = []
        for j in range(3):
            states = torch.cat([caches[i][blk][j][0] for i in range(B)], dim=0)
            convs = tuple(
                torch.cat([caches[i][blk][j][1][c] for i in range(B)], dim=0).contiguous()
                for c in range(3)
            )
            block_cache.append((states, convs))

        latents = caches[0][blk][3]
        dc = latents.shape[-1]
        batched_latent = latents.new_zeros((B, max_len, dc))
        for i, L in enumerate(lengths):
            batched_latent[i, :L] = caches[i][blk][3][0]
        block_cache.append(batched_latent)
        batched.append(block_cache)

    attn_mask = torch.zeros((B, 1, 1, max_len), dtype=torch.bool, device=device)
    for i, L in enumerate(lengths):
        attn_mask[i, 0, 0, :L] = True

    return batched, attn_mask


def generate_batch_minik3(
    model,
    tokenizer,
    batch_prompt_ids,
    max_new_tokens,
    until,
    stop_ids,
    device,
    dtype,
    temperature=0.0,
    top_p=1.0,
    ban_first_id=None,
    starts_in_think=False,
):
    B = len(batch_prompt_ids)
    use_autocast = device.type == "cuda" and dtype != torch.float32

    caches = []
    lengths = []
    first_logits = []

    with torch.inference_mode(), torch.autocast(device.type, dtype=dtype, enabled=use_autocast):
        for ids in batch_prompt_ids:
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits, cache = model(x, use_cache=True)
            first_logits.append(logits[0, -1])
            caches.append(cache)
            lengths.append(len(ids))

        last_logits = torch.stack(first_logits, dim=0)
        batched_cache, attn_mask = collate_caches(caches, lengths, device)
        del caches, first_logits

        gen_ids = [[] for _ in range(B)]
        done = [False] * B
        stop_reasons = ["length"] * B
        one_true = torch.ones((B, 1, 1, 1), dtype=torch.bool, device=device)

        for step in range(max_new_tokens):
            next_list = []
            for i in range(B):
                if done[i]:
                    next_list.append(PAD_ID)
                    continue

                step_logits = last_logits[i]
                if step == 0 and ban_first_id is not None:
                    step_logits = step_logits.clone()
                    step_logits[ban_first_id] = float("-inf")

                if temperature <= 0.0:
                    tok_id = int(step_logits.argmax(dim=-1).item())
                else:
                    tok_id = sample_next_token(
                        step_logits,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=0,
                        generated_ids=gen_ids[i],
                        rep_penalty=1.0,
                    )

                if tok_id in stop_ids:
                    done[i] = True
                    stop_reasons[i] = "eos"
                    next_list.append(PAD_ID)
                    continue

                gen_ids[i].append(tok_id)
                next_list.append(tok_id)

                if until:
                    decoded = tokenizer.decode(gen_ids[i], skip_special_tokens=False)
                    visible, in_think = strip_thinking(decoded, starts_in_think=starts_in_think)
                    if not in_think:
                        _, hit = truncate_at_until(visible, until)
                        if hit:
                            done[i] = True
                            stop_reasons[i] = "until"

            if all(done) or step == max_new_tokens - 1:
                break

            next_tokens = torch.tensor(next_list, dtype=torch.long, device=device)[:, None]
            attn_mask = torch.cat((attn_mask, one_true), dim=-1)
            logits, batched_cache = model(
                next_tokens,
                cache=batched_cache,
                use_cache=True,
                attn_mask=attn_mask,
            )
            last_logits = logits[:, -1]

    outputs = []
    unclosed = 0
    for i in range(B):
        raw = tokenizer.decode(gen_ids[i], skip_special_tokens=False)
        visible, in_think = strip_thinking(raw, starts_in_think=starts_in_think)
        if in_think:
            unclosed += 1
        visible, _ = truncate_at_until(visible, until)
        outputs.append(visible)

    return outputs, stop_reasons, unclosed


class MiniK3ChatLM(MiniK3LM):
    def __init__(
        self,
        model,
        tokenizer_path="tokenizer/tokenizer-32K.json",
        batch_size=32,
        max_len=2048,
        max_gen_toks=1024,
        think_mode="auto",
        device="cuda",
        dtype=torch.bfloat16,
    ):
        super().__init__(
            model=model,
            tokenizer_path=tokenizer_path,
            batch_size=batch_size,
            max_len=max_len,
            prepend_eot=False,
            device=device,
        )
        self._max_gen_toks = max_gen_toks
        self.think_mode = think_mode
        self._dtype = dtype
        self.stop_ids = {
            self.tokenizer.token_to_id("<|im_end|>"),
            self.tokenizer.token_to_id("<|endoftext|>"),
        }
        self.stop_ids.discard(None)
        self.end_think_id = self.tokenizer.token_to_id("</think>")
        self.gen_stats = {"eos": 0, "until": 0, "length": 0, "unclosed_think": 0}

    @property
    def max_gen_toks(self):
        return self._max_gen_toks

    @property
    def tokenizer_name(self):
        return f"mini_k3:{self.think_mode}"

    def chat_template(self, chat_template=False):
        return "mini_k3" if chat_template else None

    def apply_chat_template(self, chat_history, add_generation_prompt=True):
        out = "<|endoftext|>"
        for msg in chat_history:
            role = msg["role"]
            content = msg["content"]
            if role == "assistant" and "<think>" not in content:
                content = f"<think>\n</think>\n{content}"
            out += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        if add_generation_prompt:
            out += f"<|im_start|>assistant\n{think_prefix(self.think_mode)}"
        return out

    def generate_until(self, requests, disable_tqdm=False):
        results = [None] * len(requests)
        groups = {}

        for idx, req in enumerate(requests):
            ctx, gen_kwargs = req.args
            kw = dict(gen_kwargs or {})
            until = tuple(kw.get("until", []) or [])
            max_new = min(int(kw.get("max_gen_toks", self._max_gen_toks)), self._max_gen_toks)
            do_sample = bool(kw.get("do_sample", False))
            temp = float(kw.get("temperature", 0.0)) if do_sample else 0.0
            top_p = float(kw.get("top_p", 1.0))

            ids = self.tok_encode(ctx, add_special_tokens=False)
            if len(ids) > self.max_len:
                ids = ids[-self.max_len:]

            key = (until, max_new, temp, top_p)
            groups.setdefault(key, []).append((idx, ids, req.args))

        pbar = tqdm(total=len(requests), desc="Generating", disable=disable_tqdm)

        for (until, max_new, temp, top_p), items in groups.items():
            items.sort(key=lambda item: len(item[1]), reverse=True)

            for start in range(0, len(items), self.batch_size):
                chunk = items[start:start + self.batch_size]
                batch_ids = [item[1] for item in chunk]

                texts, reasons, unclosed = generate_batch_minik3(
                    model=self.model,
                    tokenizer=self.tokenizer,
                    batch_prompt_ids=batch_ids,
                    max_new_tokens=max_new,
                    until=list(until),
                    stop_ids=self.stop_ids,
                    device=self._device,
                    dtype=self._dtype,
                    temperature=temp,
                    top_p=top_p,
                    ban_first_id=self.end_think_id if self.think_mode == "on" else None,
                    starts_in_think=self.think_mode == "on",
                )

                self.gen_stats["unclosed_think"] += unclosed
                for reason in reasons:
                    self.gen_stats[reason] = self.gen_stats.get(reason, 0) + 1

                for (idx, _, raw_args), text in zip(chunk, texts):
                    results[idx] = text
                    self.cache_hook.add_partial("generate_until", raw_args, text)

                pbar.update(len(chunk))

        pbar.close()
        return results


class HFChatLM(TemplateLM):
    def __init__(
        self,
        model_id,
        batch_size=32,
        max_len=2048,
        max_gen_toks=1024,
        trust_remote_code=False,
        device="cuda",
    ):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._device = torch.device(device)
        self._batch_size = batch_size
        self.max_len = max_len
        self._max_gen_toks = max_gen_toks

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16 if self._device.type == "cuda" else torch.float32,
            trust_remote_code=trust_remote_code,
        ).to(self._device).eval()

        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        self.eos_token_id = gen_eos if gen_eos is not None else self.tokenizer.eos_token_id
        if isinstance(self.eos_token_id, (list, tuple, set)):
            self.eos_set = set(self.eos_token_id)
        elif self.eos_token_id is not None:
            self.eos_set = {self.eos_token_id}
        else:
            self.eos_set = set()

        self.gen_stats = {"eos": 0, "until": 0, "length": 0, "unclosed_think": 0}

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def max_gen_toks(self):
        return self._max_gen_toks

    @property
    def tokenizer_name(self):
        return getattr(self.tokenizer, "name_or_path", "hf")

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    def tok_encode(self, string, add_special_tokens=False, **kwargs):
        return self.tokenizer.encode(string, add_special_tokens=bool(add_special_tokens))

    def apply_chat_template(self, chat_history, add_generation_prompt=True):
        return self.tokenizer.apply_chat_template(
            chat_history,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

    def _loglikelihood_tokens(self, requests, disable_tqdm=False):
        results = [None] * len(requests)
        items = []

        for idx, (raw, ctx_ids, cont_ids) in enumerate(requests):
            if not cont_ids:
                results[idx] = (0.0, True)
                continue
            if len(cont_ids) > self.max_len:
                cont_ids = cont_ids[-self.max_len:]
            inp = (ctx_ids + cont_ids)[:-1][-self.max_len:]
            items.append((idx, inp, cont_ids, raw))

        items.sort(key=lambda item: len(item[1]), reverse=True)
        pad_id = self.tokenizer.pad_token_id
        pbar = tqdm(total=len(items), desc="Scoring", disable=disable_tqdm)

        for start in range(0, len(items), self.batch_size):
            chunk = items[start:start + self.batch_size]
            max_t = len(chunk[0][1])

            x = torch.full((len(chunk), max_t), pad_id, dtype=torch.long)
            attn = torch.zeros((len(chunk), max_t), dtype=torch.long)
            for row, (_, inp, _, _) in enumerate(chunk):
                x[row, :len(inp)] = torch.tensor(inp, dtype=torch.long)
                attn[row, :len(inp)] = 1
            x = x.to(self._device)
            attn = attn.to(self._device)

            with torch.inference_mode(), torch.autocast(self._device.type, dtype=torch.bfloat16, enabled=self._device.type == "cuda"):
                logits = self.model(input_ids=x, attention_mask=attn).logits

            for row, (idx, inp, cont_ids, raw) in enumerate(chunk):
                seq_len = len(inp)
                n_cont = len(cont_ids)
                cont_logits = logits[row, seq_len - n_cont:seq_len].float()
                targets = torch.tensor(cont_ids, dtype=torch.long, device=self._device)
                log_probs = F.log_softmax(cont_logits, dim=-1)
                total_lp = log_probs.gather(-1, targets[:, None]).sum().item()
                is_greedy = bool((cont_logits.argmax(dim=-1) == targets).all().item())
                res = (total_lp, is_greedy)
                results[idx] = res
                self.cache_hook.add_partial("loglikelihood", raw, res)

            pbar.update(len(chunk))

        pbar.close()
        return results

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        raise NotImplementedError

    def generate_until(self, requests, disable_tqdm=False):
        results = [None] * len(requests)
        groups = {}

        for idx, req in enumerate(requests):
            ctx, gen_kwargs = req.args
            kw = dict(gen_kwargs or {})
            until = tuple(kw.get("until", []) or [])
            max_new = min(int(kw.get("max_gen_toks", self._max_gen_toks)), self._max_gen_toks)
            do_sample = bool(kw.get("do_sample", False))
            temp = float(kw.get("temperature", 0.0)) if do_sample else 0.0
            top_p = float(kw.get("top_p", 1.0))

            ids = self.tok_encode(ctx, add_special_tokens=False)
            if len(ids) > self.max_len:
                ids = ids[-self.max_len:]

            key = (until, max_new, temp, top_p)
            groups.setdefault(key, []).append((idx, ids, req.args))

        pad_id = self.tokenizer.pad_token_id
        use_fast = hasattr(self.model, "fast_generate") and self._device.type == "cuda"
        pbar = tqdm(total=len(requests), desc="Generating", disable=disable_tqdm)

        for (until, max_new, temp, top_p), items in groups.items():
            if use_fast:
                id_lists = [item[1] for item in items]
                out_lists = self.model.fast_generate(
                    id_lists,
                    max_new_tokens=max_new,
                    temperature=temp,
                    top_p=top_p,
                    stop_ids=tuple(self.eos_set) if self.eos_set else None,
                    slots=min(self.batch_size, len(id_lists)),
                )
                for (idx, _, raw_args), tok_list in zip(items, out_lists):
                    ctx = raw_args[0]
                    hit_eos = any(t in self.eos_set for t in tok_list)
                    raw = self.tokenizer.decode(tok_list, skip_special_tokens=False)
                    visible, in_think = strip_thinking(raw, starts_in_think=ctx.rstrip().endswith("<think>"))
                    if in_think:
                        self.gen_stats["unclosed_think"] += 1
                    for sp in self.tokenizer.all_special_tokens:
                        if sp:
                            visible = visible.replace(sp, "")
                    visible = visible.lstrip("\n") if raw.lstrip().startswith("</think>") or "</think>" in raw else visible
                    visible, hit = truncate_at_until(visible, until)
                    if hit:
                        self.gen_stats["until"] += 1
                    elif hit_eos:
                        self.gen_stats["eos"] += 1
                    else:
                        self.gen_stats["length"] += 1
                    results[idx] = visible
                    self.cache_hook.add_partial("generate_until", raw_args, visible)
                pbar.update(len(items))
                continue

            items.sort(key=lambda item: len(item[1]), reverse=True)

            for start in range(0, len(items), self.batch_size):
                chunk = items[start:start + self.batch_size]
                max_t = len(chunk[0][1])

                x = torch.full((len(chunk), max_t), pad_id, dtype=torch.long)
                attn = torch.zeros((len(chunk), max_t), dtype=torch.long)
                for row, (_, ids, _) in enumerate(chunk):
                    L = len(ids)
                    x[row, max_t - L:] = torch.tensor(ids, dtype=torch.long)
                    attn[row, max_t - L:] = 1

                x = x.to(self._device)
                attn = attn.to(self._device)

                gen_cfg = {
                    "max_new_tokens": max_new,
                    "do_sample": temp > 0.0,
                    "pad_token_id": pad_id,
                    "eos_token_id": self.eos_token_id,
                }
                if temp > 0.0:
                    gen_cfg["temperature"] = temp
                    gen_cfg["top_p"] = top_p

                with torch.inference_mode():
                    out_ids = self.model.generate(input_ids=x, attention_mask=attn, **gen_cfg)

                for row, (idx, _, raw_args) in enumerate(chunk):
                    ctx = raw_args[0]
                    gen_toks = out_ids[row, max_t:]
                    tok_list = gen_toks.tolist()
                    hit_eos = any(t in self.eos_set for t in tok_list)
                    raw = self.tokenizer.decode(gen_toks, skip_special_tokens=False)
                    visible, in_think = strip_thinking(raw, starts_in_think=ctx.rstrip().endswith("<think>"))
                    if in_think:
                        self.gen_stats["unclosed_think"] += 1
                    for sp in self.tokenizer.all_special_tokens:
                        if sp:
                            visible = visible.replace(sp, "")
                    visible, hit = truncate_at_until(visible, until)
                    if hit:
                        self.gen_stats["until"] += 1
                    elif hit_eos:
                        self.gen_stats["eos"] += 1
                    else:
                        self.gen_stats["length"] += 1

                    results[idx] = visible
                    self.cache_hook.add_partial("generate_until", raw_args, visible)

                pbar.update(len(chunk))

        pbar.close()
        return results


def main():
    parser = argparse.ArgumentParser(description="Run generative SFT benchmarks on Mini-K3 or a HuggingFace model.")
    parser.add_argument("--ckpt", type=Path, default=Path("runs/general_sft/Mini-K3_general_sft_14000.pt"))
    parser.add_argument("--hf-model", type=str, default=None, help="HuggingFace model ID to evaluate instead of --ckpt.")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer-32K.json"))
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--max-gen-toks", type=int, default=1024)
    parser.add_argument("--think", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--num-fewshot", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow-code-eval", action="store_true", help="Required for executable code tasks (mbpp, humaneval).")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--samples-out", type=Path, default=None, help="Optional JSONL path to save per-example generations.")
    args = parser.parse_args()

    if args.allow_code_eval:
        os.environ["HF_ALLOW_CODE_EVAL"] = "1"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.hf_model is not None:
        print(f"Loading HF model {args.hf_model} on {device}...", flush=True)
        lm = HFChatLM(
            model_id=args.hf_model,
            batch_size=args.batch_size,
            max_len=args.max_len,
            max_gen_toks=args.max_gen_toks,
            trust_remote_code=args.trust_remote_code,
            device=str(device),
        )
    else:
        print(f"Loading {args.ckpt} on {device} (think={args.think})...", flush=True)
        model, _ = load_model(args.ckpt, device)
        lm = MiniK3ChatLM(
            model=model,
            tokenizer_path=args.tokenizer,
            batch_size=args.batch_size,
            max_len=args.max_len,
            max_gen_toks=args.max_gen_toks,
            think_mode=args.think,
            device=str(device),
        )

    apply_chat = not args.no_chat_template
    task_manager = TaskManager()
    output = lm_eval.simple_evaluate(
        model=lm,
        tasks=args.tasks,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        apply_chat_template=apply_chat,
        fewshot_as_multiturn=apply_chat,
        confirm_run_unsafe_code=args.allow_code_eval,
        log_samples=args.samples_out is not None,
        task_manager=task_manager,
    )

    print(make_table(output))
    print(f"Generation stop stats: {lm.gen_stats}", flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": args.hf_model if args.hf_model is not None else str(args.ckpt),
            "think": None if args.hf_model is not None else args.think,
            "apply_chat_template": apply_chat,
            "max_gen_toks": args.max_gen_toks,
            "limit": args.limit,
            "gen_stats": lm.gen_stats,
            "results": output["results"],
        }
        args.out.write_text(json.dumps(payload, indent=2))

    if args.samples_out is not None and "samples" in output:
        args.samples_out.parent.mkdir(parents=True, exist_ok=True)
        with args.samples_out.open("w", encoding="utf-8") as f:
            for task_name, rows in output["samples"].items():
                for row in rows:
                    record = {
                        "task": task_name,
                        "doc_id": row.get("doc_id"),
                        "resp": row.get("resps"),
                        "filtered_resps": row.get("filtered_resps"),
                        "target": row.get("target"),
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
