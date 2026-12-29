import argparse
import json
from pathlib import Path

import lm_eval
from lm_eval.api.model import TemplateLM
from lm_eval.api.registry import register_model
from lm_eval.tasks import TaskManager
from lm_eval.utils import make_table
from tokenizers import Tokenizer
from tqdm import tqdm
import torch
import torch.nn.functional as F

from config import ModelConfig
from model.model import MiniK3
from util import EOT_ID


TASKS = [
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "sciq",
    "piqa",
    "lambada_openai",
    "arithmark3",
]


def load_model(ckpt_path, device="cuda"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    if isinstance(ckpt, dict) and "model" in ckpt:
        model_cfg = ModelConfig(**ckpt["model_cfg"])
        state = ckpt["model"]
    else:
        model_cfg = ModelConfig()
        state = ckpt

    model = MiniK3(model_cfg)
    model.load_state_dict(state)
    return model.to(device).eval()


@register_model("Mini-K3")
class MiniK3LM(TemplateLM):
    def __init__(
        self,
        model,
        tokenizer_path="tokenizer/tokenizer-32K.json",
        batch_size=16,
        max_len=2048,
        prepend_eot=False,
        chat_format=False,
        device="cuda",
    ):
        super().__init__()
        self.model = model
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._batch_size = batch_size
        self.max_len = max_len
        self.prepend_eot = prepend_eot
        self.chat_format = chat_format
        self._device = torch.device(device)


    @property
    def batch_size(self):
        return self._batch_size

    @property
    def eot_token_id(self):
        return EOT_ID

    @property
    def tokenizer_name(self):
        return "mini_k3_32k"

    def tok_encode(self, string, add_special_tokens=None, **kwargs):
        return self.tokenizer.encode(string, add_special_tokens=bool(add_special_tokens)).ids

                
    def chat_template(self, chat_template=False):
        return "mini_k3"


    def apply_chat_template(
        self,
        chat_history,
        add_generation_prompt=True,
    ):
        out = "<|endoftext|>"

        for msg in chat_history:
            role = msg["role"]
            content = msg["content"]

            if role == "user":
                content = content.removesuffix("\nAnswer:")

            if role == "assistant" and "<think>" not in content:
                content = f"<think>\n</think>\n{content}"

            out += f"<|im_start|>{role}\n{content}<|im_end|>\n"

        if add_generation_prompt:
            out += "<|im_start|>assistant\n<think>\n</think>\nAnswer: "

        return out


    def _loglikelihood_tokens(self, requests, disable_tqdm=False):
        results = [None] * len(requests)
        by_inp = {}

        

        for idx, (raw, ctx_ids, cont_ids) in enumerate(requests):

            if not cont_ids:
                results[idx] = (0.0, True)
                continue

            if self.prepend_eot and (not ctx_ids or ctx_ids[0] != EOT_ID) and not self.chat_format:
                ctx_ids = [EOT_ID] + ctx_ids

            if len(cont_ids) > self.max_len:
                cont_ids = cont_ids[-self.max_len:]

            inp = tuple((ctx_ids + cont_ids)[:-1][-self.max_len:])
            by_inp.setdefault(inp, []).append((idx, cont_ids, raw))

        items = sorted(by_inp.items(), key=lambda item: len(item[0]), reverse=True)

        pbar = tqdm(total=len(items), desc="Scoring", disable=disable_tqdm)

        for start in range(0, len(items), self.batch_size):
            chunk = items[start:start + self.batch_size]
            max_t = len(chunk[0][0])

            x = torch.zeros((len(chunk), max_t), dtype=torch.long)
            for row, (inp, _) in enumerate(chunk):
                x[row, :len(inp)] = torch.tensor(inp, dtype=torch.long)
            x = x.to(self._device)

            with torch.inference_mode(), torch.autocast(self._device.type, dtype=torch.bfloat16):
                logits, _ = self.model(x)

            for row, (inp, group) in enumerate(chunk):
                seq_len = len(inp)
                for idx, cont_ids, raw in group:
                    n_cont = len(cont_ids)

                    cont_logits = logits[row, seq_len - n_cont:seq_len].float()
                    targets = torch.tensor(cont_ids, dtype=torch.long, device=self._device)

                    log_probs = F.log_softmax(cont_logits, dim=-1)
                    total_lp = log_probs.gather(-1, targets[:, None]).sum().item()
                    is_greedy = bool((cont_logits.argmax(dim=-1) == targets).all().item())

                    res = (total_lp, is_greedy)
                    results[idx] = res
                    self.cache_hook.add_partial("loglikelihood", raw, res)

            del logits
            pbar.update(len(chunk))

        pbar.close()
        return results

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        raise NotImplementedError

    def generate_until(self, requests, disable_tqdm=False):
        raise NotImplementedError


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run pretrain benchmarks on a Mini-K3 checkpoint.")
    parser.add_argument("--ckpt", type=Path, default=Path("runs/25B/Mini-K3_25B_s6_r030_20000.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer-32K.json"))
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--prepend-eot", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--chat-format", action="store_true")
    args = parser.parse_args()

    model = load_model(args.ckpt)
    lm = MiniK3LM(
        model,
        tokenizer_path=args.tokenizer,
        batch_size=args.batch_size,
        prepend_eot=args.prepend_eot,
        chat_format=args.chat_format
    )

    task_manager = TaskManager(include_path=str(Path(__file__).with_name("tasks")))
    output = lm_eval.simple_evaluate(
        model=lm,
        tasks=args.tasks,
        limit=args.limit,
        task_manager=task_manager,
        apply_chat_template=args.chat_format,
        fewshot_as_multiturn=args.chat_format,
    )

    print(make_table(output))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(output["results"], indent=2))
