import gc
from datetime import datetime
from time import perf_counter

import torch
import numpy as np
import wandb

from config import *
from optimization.optim import init_optim
from optimization.scheduler import WSDScheduler
from model.model import MiniK3
from util import EOT_ID, document_boundaries, document_mask


def atomic_save(state, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def save_checkpoint(path, update, model, muon, adam, muon_sched, adam_sched, pos, train_cfg, model_cfg, train_end, run_id):
    atomic_save({
        "update": update,
        "model": model.state_dict(),
        "muon": muon.state_dict(),
        "adam": adam.state_dict(),
        "muon_sched": muon_sched.state_dict(),
        "adam_sched": adam_sched.state_dict(),
        "pos": dict(pos),
        "train_cfg": train_cfg.model_dump(mode="json"),
        "model_cfg": model_cfg.model_dump(mode="json"),
        "train_end": train_end,
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
        "wandb_id": run_id,
    }, path)


def load_checkpoint(path, model, muon, adam, muon_sched, adam_sched, train_cfg, model_cfg, train_end):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if "train_cfg" not in checkpoint:
        raise ValueError(f"{path} lacks resume metadata. Use a new run name or a full checkpoint.")

    saved = checkpoint["train_cfg"]
    current = train_cfg.model_dump(mode="json")
    allowed = {"checkpoint_every", "latest_every", "save_path", "log", "eval_every"}
    changed = [k for k in current if k not in allowed and current[k] != saved.get(k)]

    if changed or list(saved["split"]) != list(train_cfg.split):
        raise ValueError(f"Training settings changed since {path}: {changed or ['split order']}")

    if checkpoint["model_cfg"] != model_cfg.model_dump(mode="json") or checkpoint["train_end"] != train_end:
        raise ValueError(f"Model configuration or data split differs from {path}")

    update = checkpoint["update"]
    pos = checkpoint["pos"]

    if not 0 <= update <= train_cfg.num_updates:
        raise ValueError(f"Invalid update in {path}")

    tst_updates = min(update, int(train_cfg.num_updates * train_cfg.tst_r))
    consumed = tst_updates * window_len(train_cfg, True) + (update - tst_updates) * window_len(train_cfg, False)

    if pos != {name: rows * consumed for name, rows in rows_per_source(train_cfg).items()}:
        raise ValueError(f"Data offsets disagree with update {update} in {path}")

    if any(checkpoint[key]["last_epoch"] != update for key in ("muon_sched", "adam_sched")):
        raise ValueError(f"Scheduler step disagrees with update {update} in {path}")

    model.load_state_dict(checkpoint["model"])
    muon.load_state_dict(checkpoint["muon"])
    adam.load_state_dict(checkpoint["adam"])
    muon_sched.load_state_dict(checkpoint["muon_sched"])
    adam_sched.load_state_dict(checkpoint["adam_sched"])
    torch.set_rng_state(checkpoint["cpu_rng"])
    torch.cuda.set_rng_state(checkpoint["cuda_rng"])

    return update, pos, checkpoint["wandb_id"]


def split_data(arr, val_seqs, seq_len):
    need = val_seqs * (seq_len + 1)

    end = len(arr) - need
    while end > 0:
        start = max(0, end - 1_000_000)
        eots = np.flatnonzero(arr[start:end] == EOT_ID)
        if len(eots):
            cut = start + int(eots[-1]) + 1
            break
        end = start
    else:
        raise ValueError("No EOT boundary before the requested validation windows")

    windows = []

    for i in range(val_seqs):
        start = cut + (i * (seq_len + 1))
        windows.append(arr[start:start + seq_len + 1])

    val = torch.from_numpy(np.stack(windows).astype(np.int64))
    return cut, val


def rows_per_source(cfg):
    rows = {name: cfg.seqs_per_update * share for name, share in cfg.split.items()}
    assert all(r.is_integer() for r in rows.values()), "split * seqs_per_update must be whole rows"
    return {name: int(r) for name, r in rows.items()}


def window_len(cfg, tst):
    return (cfg.seq_len + 1) * (cfg.tst_s if tst else 1)


def check_data(cfg, rows, train_end):
    tst_updates = int(cfg.tst_r * cfg.num_updates)
    per_row = tst_updates * window_len(cfg, True) + (cfg.num_updates - tst_updates) * window_len(cfg, False)

    for name, k in rows.items():
        need = k * per_row

        print(f"{name}: needs {need / 1e9:.2f}B of {train_end[name] / 1e9:.2f}B available")

        if need > train_end[name]:
            raise RuntimeError(f"{name}: run needs {need:,} tokens, only {train_end[name]:,} before the validation cut")


def get_batch(cfg, tst, data, rows, pos):
    n = window_len(cfg, tst)
    out = []

    for name, k in rows.items():
        for _ in range(k):

            x = data[name][pos[name]:pos[name] + n]
            out.append(x.reshape(cfg.seq_len + 1, cfg.tst_s) if tst else x)

            pos[name] += n

    return torch.from_numpy(np.stack(out).astype(np.int64))


def batch_loss(model, x, tst=False):
    input_ids = x[:, :-1]
    targets = x[:, 1:]
    cu_seqlens, doc_ids = document_boundaries(input_ids)
    attn_mask = document_mask(doc_ids)

    return model(input_ids, targets, tst=tst, cu_seqlens=cu_seqlens, attn_mask=attn_mask)


@torch.no_grad()
def evaluate(model, val_sets, micro_batch, split):
    model.eval()
    losses = {}

    for name, seqs in val_sets.items():
        total = 0.0

        for micro in seqs.split(micro_batch):
            x = micro.pin_memory().to("cuda", non_blocking=True)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, z_loss = batch_loss(model, x)
                total += (loss - z_loss).item() * len(micro)

        losses[f"val_loss/{name}"] = total / len(seqs)

    losses["val_loss/mix"] = sum(split[n] * losses[f"val_loss/{n}"] for n in split)

    model.train()
    return losses


def train_update(update, model, train_cfg, tst, muon_optim, adam_optim, muon_sched, adam_sched, data, pos, rows, first_update=False):
    update_loss = torch.zeros((), device="cuda")
    update_z_loss = torch.zeros((), device="cuda")
    batch = get_batch(train_cfg, tst, data, rows, pos)

    muon_optim.zero_grad(set_to_none=True)
    adam_optim.zero_grad(set_to_none=True)

    for micro in batch.split(train_cfg.micro_batch):
        x = micro.pin_memory().to("cuda", non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, z_loss = batch_loss(model, x, tst=tst)
            scale = len(micro) / train_cfg.seqs_per_update

            loss = loss * scale
            z_loss = z_loss * scale


        loss.backward()

        if first_update:
            gc.collect()

        update_loss += loss.detach()
        update_z_loss += z_loss.detach()

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.optim.grad_clip)
    muon_optim.step()
    adam_optim.step()
    muon_sched.step()
    adam_sched.step()

    return update_loss, update_z_loss, grad_norm



def train(model, train_cfg, muon_optim, adam_optim, muon_sched, adam_sched, val_sets, data, train_end, model_cfg, start_update, pos, run_id):
    model.train()
    rows = rows_per_source(train_cfg)
    check_data(train_cfg, rows, train_end)
    tst_end = int(train_cfg.num_updates * train_cfg.tst_r)
    cooldown_start = train_cfg.num_updates - train_cfg.cooldown_updates

    for update in range(start_update, train_cfg.num_updates):
        tst = update < tst_end

        if train_cfg.log and update % train_cfg.eval_every == 0:
            wandb.log(evaluate(model, val_sets, train_cfg.micro_batch, train_cfg.split), step=update)

        update_loss, update_z_loss, grad_norm = train_update(
            update,
            model,
            train_cfg,
            tst,
            muon_optim,
            adam_optim,
            muon_sched,
            adam_sched,
            data,
            pos,
            rows,
            first_update=update == start_update or update == tst_end,
        )

        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite grad norm at update {update}")

        if train_cfg.log:
            wandb.log({
                "loss": (update_loss - update_z_loss).item(),
                "z_loss": update_z_loss.item(),
                "total_loss": update_loss.item(),
                "grad_norm": grad_norm.item(),
                "muon_lr": muon_sched.get_last_lr()[0],
                "adam_lr": adam_sched.get_last_lr()[0],
                "tokens_seen": sum(pos.values())
            }, step=update)

        completed = update + 1
        saves = []
        if completed == tst_end:
            saves.append("tst")
        if completed == cooldown_start and train_cfg.cooldown_updates:
            saves.append("stable")
        if completed % train_cfg.checkpoint_every == 0:
            saves.append(str(completed))
        if saves or completed % train_cfg.latest_every == 0 or completed == train_cfg.num_updates:
            saves.append("latest")

        for suffix in saves:
            path = train_cfg.save_path / f"{train_cfg.model_name}_{suffix}.pt"
            started = perf_counter()
            save_checkpoint(
                path,
                completed, model, muon_optim, adam_optim, muon_sched, adam_sched,
                pos, train_cfg, model_cfg, train_end, run_id,
            )
            if suffix == "latest":
                print(
                    f"[{datetime.now():%Y-%m-%d %H:%M:%S}] Saved latest checkpoint "
                    f"at update {completed:,}/{train_cfg.num_updates:,} "
                    f"in {perf_counter() - started:.2f}s ({path})",
                    flush=True,
                )

    if train_cfg.log:
        wandb.log(evaluate(model, val_sets, train_cfg.micro_batch, train_cfg.split), step=train_cfg.num_updates)



if __name__ == "__main__":

    model_cfg = ModelConfig()
    train_cfg = TrainConfig()
    #train_cfg.log = False

    print(train_cfg.num_updates)

    optim_cfg = train_cfg.optim
    muon_sched_cfg = SchedulerConfig(
        base_lr=optim_cfg.muon_lr,
        warmup=train_cfg.warmup_updates,
        cooldown=train_cfg.cooldown_updates,
        total=train_cfg.num_updates
    )
    adam_sched_cfg = SchedulerConfig(
        base_lr=optim_cfg.adam_lr,
        warmup=train_cfg.warmup_updates,
        cooldown=train_cfg.cooldown_updates,
        total=train_cfg.num_updates
    )

    torch.manual_seed(train_cfg.seed)
    torch.set_float32_matmul_precision("high")

    model = MiniK3(model_cfg).to("cuda")
    model.compile(mode="max-autotune-no-cudagraphs")

    muon_optim, adam_optim = init_optim(model, optim_cfg)

    muon_sched = WSDScheduler(muon_optim, muon_sched_cfg)
    adam_sched = WSDScheduler(adam_optim, adam_sched_cfg)


    data = {
        name: np.memmap(train_cfg.data_dir / f"{name}.bin", dtype="<u2", mode="r")
        for name in train_cfg.split
    }

    train_end = {}
    val_sets = {}

    for name in train_cfg.split:
        train_end[name], val_sets[name] = split_data(data[name], train_cfg.val_seqs, train_cfg.seq_len)

    latest = train_cfg.save_path / f"{train_cfg.model_name}_latest.pt"
    start_update = 0
    pos = {name: 0 for name in train_cfg.split}
    run_id = None

    if latest.exists():
        start_update, pos, run_id = load_checkpoint(
            latest, model, muon_optim, adam_optim, muon_sched, adam_sched,
            train_cfg, model_cfg, train_end,
        )
        print(f"Loaded {latest} at {start_update}/{train_cfg.num_updates} completed updates")

    final = train_cfg.save_path / f"{train_cfg.model_name}_final.pt"
    if start_update == train_cfg.num_updates:
        if not train_cfg.profile and not final.exists():
            atomic_save(model.state_dict(), final)


    if train_cfg.log:
        run = wandb.init(
            id=run_id,
            resume="must" if run_id else None,
            project="Mini-k3",
            name=train_cfg.model_name,
            config={
                "model": train_cfg.model,
                "num_params": sum(p.numel() for p in model.parameters()),
                "model_cfg": model_cfg.model_dump(),

                "optim_cfg": optim_cfg.model_dump(),
                "muon_sched_cfg": muon_sched_cfg.model_dump(),
                "adam_sched_cfg": adam_sched_cfg.model_dump(),

                "train_cfg": train_cfg.model_dump(mode="json"),
                "precision": "bf16 autocast",
                "compiled": True,

                "tokenizer": "tokenizer/tokenizer-32K.json",
                "source_tokens": {name: len(arr) for name, arr in data.items()},
                "train_end": train_end,

                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
            }
        )
        run_id = run.id

    train(
        model,
        train_cfg,
        muon_optim,
        adam_optim,
        muon_sched,
        adam_sched,
        val_sets,
        data,
        train_end,
        model_cfg,
        start_update,
        pos,
        run_id,
    )

    if not train_cfg.profile:
        atomic_save(model.state_dict(), final)
    if train_cfg.log: wandb.finish()
