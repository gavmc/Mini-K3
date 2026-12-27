import gc
import json
from datetime import datetime
from time import perf_counter

import numpy as np
import torch
import wandb

from config import ModelConfig, SFTConfig, SchedulerConfig
from model.model import MiniK3
from optimization.optim import init_optim
from optimization.scheduler import WSDScheduler
from util import document_boundaries, document_mask


PAD_ID = 2
IGNORE_U16 = 65535


def atomic_save(state, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def save_checkpoint(
    path,
    update,
    tokens_seen,
    model,
    muon,
    adam,
    muon_sched,
    adam_sched,
    sft_cfg,
    model_cfg,
    num_updates,
    run_id,
):
    atomic_save({
        "update": update,
        "tokens_seen": tokens_seen,
        "num_updates": num_updates,
        "model": model.state_dict(),
        "muon": muon.state_dict(),
        "adam": adam.state_dict(),
        "muon_sched": muon_sched.state_dict(),
        "adam_sched": adam_sched.state_dict(),
        "sft_cfg": sft_cfg.model_dump(mode="json"),
        "model_cfg": model_cfg.model_dump(mode="json"),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
        "wandb_id": run_id,
    }, path)


def load_checkpoint(path, model, muon, adam, muon_sched, adam_sched, sft_cfg, model_cfg, num_updates):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if "sft_cfg" not in checkpoint:
        raise ValueError(f"{path} lacks SFT resume metadata. Use a new run name or a full checkpoint.")

    saved = checkpoint["sft_cfg"]
    current = sft_cfg.model_dump(mode="json")
    allowed = {"checkpoint_every", "latest_every", "save_path", "log", "eval_every"}
    changed = [k for k in current if k not in allowed and current[k] != saved.get(k)]

    if changed or list(saved["sources"]) != list(sft_cfg.sources):
        raise ValueError(f"SFT settings changed since {path}: {changed or ['sources order']}")

    if checkpoint["model_cfg"] != model_cfg.model_dump(mode="json") or checkpoint["num_updates"] != num_updates:
        raise ValueError(f"Model configuration or update count differs from {path}")

    update = checkpoint["update"]

    if not 0 <= update <= num_updates:
        raise ValueError(f"Invalid update in {path}")

    if any(checkpoint[key]["last_epoch"] != update for key in ("muon_sched", "adam_sched")):
        raise ValueError(f"Scheduler step disagrees with update {update} in {path}")

    model.load_state_dict(checkpoint["model"])
    muon.load_state_dict(checkpoint["muon"])
    adam.load_state_dict(checkpoint["adam"])
    muon_sched.load_state_dict(checkpoint["muon_sched"])
    adam_sched.load_state_dict(checkpoint["adam_sched"])
    torch.set_rng_state(checkpoint["cpu_rng"])
    torch.cuda.set_rng_state(checkpoint["cuda_rng"])

    return update, checkpoint["tokens_seen"], checkpoint["wandb_id"]


def build_splits(sft_cfg, offsets):
    rng = np.random.default_rng(sft_cfg.seed)
    train_examples = []
    val_by_source = {}

    for name, target in sft_cfg.sources.items():
        n_total = len(offsets[name]) - 1
        if target > n_total:
            raise ValueError(f"{name}: target {target:,} exceeds {n_total:,} saved examples")

        idx = rng.permutation(n_total)[:target]

        n_val = round(sft_cfg.val_frac * target)
        val_by_source[name] = [(name, int(i)) for i in idx[:n_val]]
        train_examples.extend((name, int(i)) for i in idx[n_val:])

    return train_examples, val_by_source


def pack_rows(examples, offsets, max_len):
    rows = []
    row = []
    cur_len = 0

    for name, idx in examples:
        length = offsets[name][idx + 1] - offsets[name][idx]
        if cur_len + length > max_len and row:
            rows.append(row)
            row = []
            cur_len = 0
        row.append((name, idx))
        cur_len += length

    if row:
        rows.append(row)
    return rows


def build_train_rows(train_examples, offsets, sft_cfg):
    rng = np.random.default_rng(sft_cfg.seed + 1)
    all_rows = []

    for _ in range(sft_cfg.epochs):
        order = rng.permutation(len(train_examples))
        shuffled = [train_examples[i] for i in order]
        all_rows.extend(pack_rows(shuffled, offsets, sft_cfg.seq_len + 1))

    return all_rows


def get_batch(batch_rows, data, targets, offsets, seq_len, batch_size=None):
    B = len(batch_rows) if batch_size is None else batch_size
    L = seq_len + 1
    x = np.full((B, L), PAD_ID, dtype=np.int64)
    y = np.full((B, L), -100, dtype=np.int64)

    for b, row in enumerate(batch_rows):
        pos = 0
        for name, idx in row:
            s = offsets[name][idx]
            e = offsets[name][idx + 1]
            n = e - s

            x[b, pos:pos + n] = data[name][s:e]
            t = targets[name][s:e].astype(np.int64)
            t[t == IGNORE_U16] = -100
            y[b, pos:pos + n] = t
            pos += n

    return torch.from_numpy(x[:, :-1]).contiguous(), torch.from_numpy(y[:, 1:]).contiguous()


def batch_loss(model, x, y):
    cu_seqlens, doc_ids = document_boundaries(x)
    attn_mask = document_mask(doc_ids)

    return model(x, y, cu_seqlens=cu_seqlens, attn_mask=attn_mask)


@torch.no_grad()
def evaluate(model, val_rows, data, targets, offsets, sft_cfg):
    model.eval()
    losses = {}

    for name, rows in val_rows.items():
        total_loss = 0.0
        total_tokens = 0

        for start in range(0, len(rows), sft_cfg.micro_batch):
            chunk = rows[start:start + sft_cfg.micro_batch]
            mx, my = get_batch(chunk, data, targets, offsets, sft_cfg.seq_len, batch_size=sft_cfg.micro_batch)
            micro_tokens = (my != -100).sum().item()
            if micro_tokens == 0:
                continue

            x = mx.pin_memory().to("cuda", non_blocking=True)
            y = my.pin_memory().to("cuda", non_blocking=True)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, z_loss = batch_loss(model, x, y)
                total_loss += (loss - z_loss).item() * micro_tokens
                total_tokens += micro_tokens

        if total_tokens > 0:
            losses[f"val_loss/{name}"] = total_loss / total_tokens

    present = [n for n in sft_cfg.sources if f"val_loss/{n}" in losses]
    if present:
        total_weight = sum(sft_cfg.sources[n] for n in present)
        losses["val_loss/mix"] = sum(
            (sft_cfg.sources[n] / total_weight) * losses[f"val_loss/{n}"]
            for n in present
        )

    model.train()
    return losses


def train_update(
    update,
    model,
    sft_cfg,
    muon_optim,
    adam_optim,
    muon_sched,
    adam_sched,
    train_rows,
    data,
    targets,
    offsets,
    first_update=False,
):
    update_loss = torch.zeros((), device="cuda")
    update_z_loss = torch.zeros((), device="cuda")

    start = update * sft_cfg.seqs_per_update
    batch_rows = train_rows[start:start + sft_cfg.seqs_per_update]
    batch_x, batch_y = get_batch(batch_rows, data, targets, offsets, sft_cfg.seq_len)
    batch_tokens = (batch_y != -100).sum().item()

    muon_optim.zero_grad(set_to_none=True)
    adam_optim.zero_grad(set_to_none=True)

    for mx, my in zip(batch_x.split(sft_cfg.micro_batch), batch_y.split(sft_cfg.micro_batch)):
        micro_tokens = (my != -100).sum().item()
        if micro_tokens == 0:
            continue

        x = mx.pin_memory().to("cuda", non_blocking=True)
        y = my.pin_memory().to("cuda", non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, z_loss = batch_loss(model, x, y)
            scale = micro_tokens / batch_tokens

            loss = loss * scale
            z_loss = z_loss * scale

        loss.backward()

        if first_update:
            gc.collect()

        update_loss += loss.detach()
        update_z_loss += z_loss.detach()

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), sft_cfg.optim.grad_clip)
    muon_optim.step()
    adam_optim.step()
    muon_sched.step()
    adam_sched.step()

    return update_loss, update_z_loss, grad_norm, batch_tokens


def train(
    model,
    sft_cfg,
    muon_optim,
    adam_optim,
    muon_sched,
    adam_sched,
    val_rows,
    train_rows,
    data,
    targets,
    offsets,
    model_cfg,
    num_updates,
    cooldown_updates,
    start_update,
    tokens_seen,
    run_id,
):
    model.train()
    cooldown_start = num_updates - cooldown_updates

    for update in range(start_update, num_updates):
        if sft_cfg.log and update % sft_cfg.eval_every == 0:
            wandb.log(evaluate(model, val_rows, data, targets, offsets, sft_cfg), step=update)

        update_loss, update_z_loss, grad_norm, batch_tokens = train_update(
            update,
            model,
            sft_cfg,
            muon_optim,
            adam_optim,
            muon_sched,
            adam_sched,
            train_rows,
            data,
            targets,
            offsets,
            first_update=update == start_update,
        )

        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite grad norm at update {update}")

        tokens_seen += batch_tokens

        if sft_cfg.log:
            wandb.log({
                "loss": (update_loss - update_z_loss).item(),
                "z_loss": update_z_loss.item(),
                "total_loss": update_loss.item(),
                "grad_norm": grad_norm.item(),
                "muon_lr": muon_sched.get_last_lr()[0],
                "adam_lr": adam_sched.get_last_lr()[0],
                "tokens_seen": tokens_seen,
            }, step=update)

        completed = update + 1
        saves = []
        if completed == cooldown_start and cooldown_updates:
            saves.append("stable")
        if completed % sft_cfg.checkpoint_every == 0:
            saves.append(str(completed))
        if saves or completed % sft_cfg.latest_every == 0 or completed == num_updates:
            saves.append("latest")

        for suffix in saves:
            path = sft_cfg.save_path / f"{sft_cfg.model_name}_{suffix}.pt"
            started = perf_counter()
            save_checkpoint(
                path,
                completed,
                tokens_seen,
                model,
                muon_optim,
                adam_optim,
                muon_sched,
                adam_sched,
                sft_cfg,
                model_cfg,
                num_updates,
                run_id,
            )
            if suffix == "latest":
                print(
                    f"[{datetime.now():%Y-%m-%d %H:%M:%S}] Saved latest checkpoint "
                    f"at update {completed:,}/{num_updates:,} "
                    f"in {perf_counter() - started:.2f}s ({path})",
                    flush=True,
                )

    if sft_cfg.log:
        wandb.log(evaluate(model, val_rows, data, targets, offsets, sft_cfg), step=num_updates)


if __name__ == "__main__":
    model_cfg = ModelConfig()
    sft_cfg = SFTConfig()

    data = {
        k: np.memmap(sft_cfg.data_dir / f"{k}.bin", dtype="<u2", mode="r")
        for k in sft_cfg.sources.keys()
    }

    targets = {
        k: np.memmap(sft_cfg.data_dir / f"{k}-tgt.bin", dtype="<u2", mode="r")
        for k in sft_cfg.sources.keys()
    }

    with open(sft_cfg.data_dir / "metadata.json") as f:
        meta = json.load(f)

    offsets = {name: meta["offsets"][i] for i, name in enumerate(sft_cfg.sources)}

    train_examples, val_by_source = build_splits(sft_cfg, offsets)
    train_rows = build_train_rows(train_examples, offsets, sft_cfg)
    val_rows = {
        name: pack_rows(exs, offsets, sft_cfg.seq_len + 1)
        for name, exs in val_by_source.items()
    }

    num_updates = len(train_rows) // sft_cfg.seqs_per_update
    warmup_updates = round(sft_cfg.warmup_frac * num_updates)
    cooldown_updates = round(sft_cfg.cooldown_frac * num_updates)

    print(f"Packed {len(train_examples):,} train examples into {len(train_rows):,} rows ({num_updates:,} updates)")

    optim_cfg = sft_cfg.optim
    muon_sched_cfg = SchedulerConfig(
        base_lr=optim_cfg.muon_lr,
        warmup=warmup_updates,
        cooldown=cooldown_updates,
        total=num_updates,
    )
    adam_sched_cfg = SchedulerConfig(
        base_lr=optim_cfg.adam_lr,
        warmup=warmup_updates,
        cooldown=cooldown_updates,
        total=num_updates,
    )

    torch.manual_seed(sft_cfg.seed)
    torch.set_float32_matmul_precision("high")

    model = MiniK3(model_cfg).to("cuda")

    latest = sft_cfg.save_path / f"{sft_cfg.model_name}_latest.pt"
    if not latest.exists():
        checkpoint = torch.load(sft_cfg.pretrained, map_location="cpu", weights_only=True)
        state = checkpoint["model"] if "model" in checkpoint else checkpoint
        model.load_state_dict(state)

    model.compile(mode="max-autotune-no-cudagraphs")

    muon_optim, adam_optim = init_optim(model, optim_cfg)

    muon_sched = WSDScheduler(muon_optim, muon_sched_cfg)
    adam_sched = WSDScheduler(adam_optim, adam_sched_cfg)

    start_update = 0
    tokens_seen = 0
    run_id = None

    if latest.exists():
        start_update, tokens_seen, run_id = load_checkpoint(
            latest,
            model,
            muon_optim,
            adam_optim,
            muon_sched,
            adam_sched,
            sft_cfg,
            model_cfg,
            num_updates,
        )
        print(f"Loaded {latest} at {start_update}/{num_updates} completed updates")

    final = sft_cfg.save_path / f"{sft_cfg.model_name}_final.pt"
    if start_update == num_updates:
        if not sft_cfg.profile and not final.exists():
            atomic_save(model.state_dict(), final)

    if sft_cfg.log:
        run = wandb.init(
            id=run_id,
            resume="must" if run_id else None,
            project="Mini-k3",
            name=sft_cfg.model_name,
            config={
                "num_params": sum(p.numel() for p in model.parameters()),
                "model_cfg": model_cfg.model_dump(),
                "optim_cfg": optim_cfg.model_dump(),
                "muon_sched_cfg": muon_sched_cfg.model_dump(),
                "adam_sched_cfg": adam_sched_cfg.model_dump(),
                "sft_cfg": sft_cfg.model_dump(mode="json"),
                "num_updates": num_updates,
                "train_rows": len(train_rows),
                "val_rows": {name: len(rows) for name, rows in val_rows.items()},
                "precision": "bf16 autocast",
                "compiled": True,
                "tokenizer": "tokenizer/tokenizer-32K.json",
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
            },
        )
        run_id = run.id

    train(
        model,
        sft_cfg,
        muon_optim,
        adam_optim,
        muon_sched,
        adam_sched,
        val_rows,
        train_rows,
        data,
        targets,
        offsets,
        model_cfg,
        num_updates,
        cooldown_updates,
        start_update,
        tokens_seen,
        run_id,
    )

    if not sft_cfg.profile:
        atomic_save(model.state_dict(), final)
    if sft_cfg.log:
        wandb.finish()
