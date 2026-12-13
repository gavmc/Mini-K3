import torch
import numpy as np
import wandb

from config import *
from optimization.optim import init_optim
from optimization.scheduler import WSDScheduler
from model.model import MiniK3


def save_checkpoint(path, update, model, muon, adam, muon_sched, adam_sched, pos):
    torch.save({
        "update": update,
        "model": model.state_dict(),
        "muon": muon.state_dict(),
        "adam": adam.state_dict(),
        "muon_sched": muon_sched.state_dict(),
        "adam_sched": adam_sched.state_dict(),
        "pos": dict(pos),
    }, path)

def split_data(arr, val_seqs, seq_len):
    need = val_seqs * (seq_len + 1)

    eots = np.flatnonzero(arr[:len(arr) - need] == 3)
    cut = int(eots[-1]) + 1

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


@torch.no_grad()
def evaluate(model, val_sets, micro_batch, split):
    model.eval()
    losses = {}

    for name, seqs in val_sets.items():
        total = 0.0

        for micro in seqs.split(micro_batch):
            x = micro.pin_memory().to("cuda", non_blocking=True)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                total += model(x[:, :-1], x[:, 1:]).item() * len(micro)

        losses[f"val_loss/{name}"] = total / len(seqs)

    losses["val_loss/mix"] = sum(split[n] * losses[f"val_loss/{n}"] for n in split)

    model.train()
    return losses


def train_update(update, model, train_cfg, tst, muon_optim, adam_optim, muon_sched, adam_sched, data, pos, rows):
    update_loss = torch.zeros((), device="cuda")
    batch = get_batch(train_cfg, tst, data, rows, pos)

    muon_optim.zero_grad(set_to_none=True)
    adam_optim.zero_grad(set_to_none=True)

    for micro in batch.split(train_cfg.micro_batch):
        x = micro.pin_memory().to("cuda", non_blocking=True)
        
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x[:, :-1], x[:, 1:], tst=tst) * (len(micro) / train_cfg.seqs_per_update)


        loss.backward()
        update_loss += loss.detach()

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.optim.grad_clip)
    muon_optim.step()
    adam_optim.step()
    muon_sched.step()
    adam_sched.step()

    return update_loss, grad_norm



def train(model, train_cfg, muon_optim, adam_optim, muon_sched, adam_sched, val_sets, data, train_end):
    model.train()

    pos = {name: 0 for name in train_cfg.split}
    rows = rows_per_source(train_cfg)
    check_data(train_cfg, rows, train_end)

    saved_pre_cooldown = False
    saved_pre_tst = False
    

    for update in range(train_cfg.num_updates):
        tst = update < int(train_cfg.num_updates * train_cfg.tst_r)

        if not saved_pre_cooldown and update > (train_cfg.num_updates - train_cfg.cooldown_updates):
            save_checkpoint(
                Path("tests/models/lr_sweep") / f"{train_cfg.model_name}_stable.pt", 
                update, 
                model,
                muon_optim,
                adam_optim,
                muon_sched,
                adam_sched,
                pos, 
            )
            saved_pre_cooldown = True

        if not saved_pre_tst and not tst and train_cfg.tst_r != 0:
            save_checkpoint(
                Path("tests/models/lr_sweep") / f"{train_cfg.model_name}_tst.pt", 
                update, 
                model,
                muon_optim,
                adam_optim,
                muon_sched,
                adam_sched,
                pos, 
            )
            saved_pre_tst = True


        if train_cfg.log and update % train_cfg.eval_every == 0:
            wandb.log(evaluate(model, val_sets, train_cfg.micro_batch, train_cfg.split), step=update)

        update_loss, grad_norm = train_update(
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
        )

        if train_cfg.log:
            wandb.log({
                "loss": update_loss.item(), 
                "grad_norm": grad_norm.item(), 
                "muon_lr": muon_sched.get_last_lr()[0], 
                "adam_lr": adam_sched.get_last_lr()[0],
                "tokens_seen": sum(pos.values())
            }, step=update)

    if train_cfg.log: wandb.log(evaluate(model, val_sets, train_cfg.micro_batch, train_cfg.split), step=train_cfg.num_updates)



if __name__ == "__main__":

    model_cfg = ModelConfig()
    train_cfg = TrainConfig()
    #train_cfg.log = False

    print(train_cfg.num_updates)

    optim_cfg = OptimConfig()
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
    train_cfg.optim = optim_cfg

    torch.manual_seed(train_cfg.seed)
    torch.set_float32_matmul_precision("high")

    print("-")
    model = MiniK3(model_cfg).to("cuda")
    model.compile(mode="max-autotune-no-cudagraphs")
    print("-")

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

    if train_cfg.log:
        wandb.init(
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
    )

    if not train_cfg.profile: torch.save(model.state_dict(), Path("tests/models/lr_sweep") / f"{train_cfg.model_name}_final.pt")
    if train_cfg.log: wandb.finish()
    
