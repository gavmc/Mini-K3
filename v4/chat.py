import argparse
from pathlib import Path
from time import perf_counter

from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from config import ModelConfig
from model.model import MiniK3


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    if isinstance(ckpt, dict) and "model" in ckpt:
        model_cfg = ModelConfig(**ckpt["model_cfg"]) if "model_cfg" in ckpt else ModelConfig()
        state = ckpt["model"]
    else:
        model_cfg = ModelConfig()
        state = ckpt

    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}

    model = MiniK3(model_cfg)
    model.load_state_dict(state)
    return model.to(device).eval(), model_cfg


def think_prefix(think_mode):
    if think_mode == "on":
        return "<think>\n"
    if think_mode == "off":
        return "<think>\n</think>\n"
    return ""


def build_prompt(history, system, think_mode):
    out = "<|endoftext|>"

    if system:
        out += f"<|im_start|>system\n{system}<|im_end|>\n"

    for user_text, assistant_text in history:
        out += f"<|im_start|>user\n{user_text}<|im_end|>\n"
        if assistant_text is not None:
            out += f"<|im_start|>assistant\n{assistant_text}<|im_end|>\n"
        else:
            out += f"<|im_start|>assistant\n{think_prefix(think_mode)}"

    return out


def sample_next_token(logits, temperature, top_p, top_k, generated_ids, rep_penalty):
    logits = logits.float().clone()

    if rep_penalty != 1.0 and generated_ids:
        seen = torch.tensor(list(set(generated_ids)), device=logits.device, dtype=torch.long)
        scores = logits[seen]
        logits[seen] = torch.where(scores < 0, scores * rep_penalty, scores / rep_penalty)

    if temperature <= 0.0:
        return int(logits.argmax(dim=-1).item())

    logits = logits / temperature

    if top_k > 0 and top_k < logits.numel():
        threshold = torch.topk(logits, top_k).values[-1]
        logits[logits < threshold] = float("-inf")

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)

        remove = cumprobs - probs > top_p
        sorted_logits[remove] = float("-inf")

        logits = torch.full_like(logits, float("-inf"))
        logits.scatter_(0, sorted_idx, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def generate(
    model,
    tokenizer,
    prompt_ids,
    max_new_tokens,
    temperature,
    top_p,
    top_k,
    rep_penalty,
    stop_ids,
    device,
    dtype,
    ban_first_id=None,
    stream=True,
):
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    use_autocast = device.type == "cuda" and dtype != torch.float32

    generated_ids = []
    printed_len = 0
    stop_reason = "length"
    started = perf_counter()

    with torch.inference_mode(), torch.autocast(device.type, dtype=dtype, enabled=use_autocast):
        logits, cache = model(x, use_cache=True)

        try:
            for step in range(max_new_tokens):
                step_logits = logits[0, -1]
                if step == 0 and ban_first_id is not None:
                    step_logits = step_logits.clone()
                    step_logits[ban_first_id] = float("-inf")

                next_id = sample_next_token(
                    step_logits,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    generated_ids=generated_ids,
                    rep_penalty=rep_penalty,
                )

                if next_id in stop_ids:
                    stop_reason = tokenizer.id_to_token(next_id) or str(next_id)
                    break

                generated_ids.append(next_id)

                if stream:
                    text = tokenizer.decode(generated_ids, skip_special_tokens=False)
                    safe_end = len(text)
                    while safe_end > printed_len and text[safe_end - 1] == "\ufffd":
                        safe_end -= 1
                    if safe_end > printed_len:
                        print(text[printed_len:safe_end], end="", flush=True)
                        printed_len = safe_end

                next_token = torch.tensor([[next_id]], dtype=torch.long, device=device)
                logits, cache = model(next_token, cache=cache, use_cache=True)
        except KeyboardInterrupt:
            stop_reason = "interrupted"

    elapsed = perf_counter() - started
    full_text = tokenizer.decode(generated_ids, skip_special_tokens=False)

    if stream and printed_len < len(full_text):
        print(full_text[printed_len:], end="", flush=True)

    return full_text, generated_ids, stop_reason, elapsed


def print_help():
    print(
        "Commands:\n"
        "  /reset                 Clear conversation history\n"
        "  /undo                  Remove the last turn\n"
        "  /retry                 Regenerate the last assistant response\n"
        "  /system <text>         Set system prompt (empty to clear)\n"
        "  /think <auto|on|off>   Control <think> prefill mode\n"
        "  /temp <float>          Set temperature (0 = greedy)\n"
        "  /top_p <float>         Set nucleus sampling top-p\n"
        "  /top_k <int>           Set top-k (0 = off)\n"
        "  /rep <float>           Set repetition penalty (1.0 = off)\n"
        "  /max_tokens <int>      Set max generated tokens per turn\n"
        "  /prompt                Print the raw formatted prompt so far\n"
        "  /help                  Show this message\n"
        "  /quit                  Exit"
    )


def main():
    parser = argparse.ArgumentParser(description="Interactive chat with Mini-K3.")
    parser.add_argument("--ckpt", type=Path, default=Path("runs/general_sft/Mini-K3_general_sft_14000.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer-32K.json"))
    parser.add_argument("--system", type=str, default=None)
    parser.add_argument("--think", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temp", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--rep-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--prompt", type=str, default=None, help="Run a single prompt and exit.")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32

    print(f"Loading {args.ckpt} on {device} ({args.dtype})...", flush=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model, _ = load_model(args.ckpt, device)

    stop_ids = {
        tokenizer.token_to_id("<|im_end|>"),
        tokenizer.token_to_id("<|endoftext|>"),
    }
    stop_ids.discard(None)
    end_think_id = tokenizer.token_to_id("</think>")

    system = args.system
    think_mode = args.think
    temp = args.temp
    top_p = args.top_p
    top_k = args.top_k
    rep_penalty = args.rep_penalty
    max_tokens = args.max_tokens

    history = []

    def run_turn(user_text):
        history.append((user_text, None))
        prompt = build_prompt(history, system, think_mode)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids

        if len(prompt_ids) > 2048:
            print(f"[warning: prompt is {len(prompt_ids)} tokens, over 2048 training context]", flush=True)

        prefix = think_prefix(think_mode)
        print("assistant> ", end="", flush=True)
        if prefix:
            print(prefix, end="", flush=True)

        gen_text, gen_ids, stop_reason, elapsed = generate(
            model=model,
            tokenizer=tokenizer,
            prompt_ids=prompt_ids,
            max_new_tokens=max_tokens,
            temperature=temp,
            top_p=top_p,
            top_k=top_k,
            rep_penalty=rep_penalty,
            stop_ids=stop_ids,
            device=device,
            dtype=dtype,
            ban_first_id=end_think_id if think_mode == "on" else None,
            stream=True,
        )
        print()

        tok_s = len(gen_ids) / elapsed if elapsed > 0 else 0.0
        print(
            f"[{len(prompt_ids)} prompt + {len(gen_ids)} gen tok | "
            f"{tok_s:.1f} tok/s | stop={stop_reason}]",
            flush=True,
        )

        history[-1] = (user_text, prefix + gen_text)

    if args.prompt is not None:
        run_turn(args.prompt)
        return

    print(
        f"Ready. think={think_mode} temp={temp} top_p={top_p} top_k={top_k} "
        f"rep={rep_penalty} max_tokens={max_tokens}. Type /help for commands."
    )

    while True:
        try:
            user_text = input("\nuser> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        stripped = user_text.strip()
        if not stripped:
            continue

        if stripped.startswith("/"):
            parts = stripped.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else ""

            if cmd in ("/quit", "/exit"):
                break
            elif cmd == "/help":
                print_help()
            elif cmd in ("/reset", "/clear"):
                history.clear()
                print("[history cleared]")
            elif cmd == "/undo":
                if history:
                    history.pop()
                    print(f"[removed last turn; {len(history)} turns left]")
                else:
                    print("[history is empty]")
            elif cmd == "/retry":
                if not history:
                    print("[nothing to retry]")
                else:
                    last_user, _ = history.pop()
                    run_turn(last_user)
            elif cmd == "/system":
                system = arg if arg else None
                print(f"[system={system!r}]")
            elif cmd == "/think":
                if arg in ("auto", "on", "off"):
                    think_mode = arg
                    print(f"[think={think_mode}]")
                else:
                    print("[usage: /think auto|on|off]")
            elif cmd == "/temp":
                try:
                    temp = float(arg)
                    print(f"[temp={temp}]")
                except ValueError:
                    print("[usage: /temp <float>]")
            elif cmd == "/top_p":
                try:
                    top_p = float(arg)
                    print(f"[top_p={top_p}]")
                except ValueError:
                    print("[usage: /top_p <float>]")
            elif cmd == "/top_k":
                try:
                    top_k = int(arg)
                    print(f"[top_k={top_k}]")
                except ValueError:
                    print("[usage: /top_k <int>]")
            elif cmd == "/rep":
                try:
                    rep_penalty = float(arg)
                    print(f"[rep_penalty={rep_penalty}]")
                except ValueError:
                    print("[usage: /rep <float>]")
            elif cmd == "/max_tokens":
                try:
                    max_tokens = int(arg)
                    print(f"[max_tokens={max_tokens}]")
                except ValueError:
                    print("[usage: /max_tokens <int>]")
            elif cmd == "/prompt":
                preview = build_prompt(history, system, think_mode)
                ids = tokenizer.encode(preview, add_special_tokens=False).ids
                print(f"--- {len(ids)} tokens ---")
                print(preview)
                print("---")
            else:
                print(f"[unknown command: {cmd}; type /help]")
            continue

        run_turn(user_text)


if __name__ == "__main__":
    main()
