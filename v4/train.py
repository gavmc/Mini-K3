import torch
import numpy as np
import wandb

from config import *
from optimization.optim import init_optim
from optimization.scheduler import WSDScheduler
from model.model import MiniK3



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


def get_batch(step, pos, train_cfg, data, train_end):
    seq_len = train_cfg.seq_len
    split = train_cfg.split

    rng = np.random.default_rng([train_cfg.seed, step])
    names = rng.choice(list(split), size=train_cfg.seqs_per_update, p=list(split.values()))
    rows = []

    for name in names:
        rows.append(torch.from_numpy(data[name][pos[name]:pos[name] + seq_len + 1]))
        pos[name] += seq_len + 1

    return torch.stack(rows)


def train_update(update, model, train_cfg, tst, muon_optim, adam_optim, muon_sched, adam_sched, val_sets, train_end, pos):
    update_loss = torch.zeros((), device="cuda")
    batch = get_batch(update, pos, train_cfg, data, train_end)

    muon_optim.zero_grad(set_to_none=True)
    adam_optim.zero_grad(set_to_none=True)

    for micro in batch.split(train_cfg.micro_batch):
        x = micro.pin_memory().to("cuda", non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x[:, :-1], x[:, 1:]) * (len(micro) / train_cfg.seqs_per_update)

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
    pos = {
        name: 0
        for name in train_cfg.split
    }
    

    for update in range(train_cfg.num_updates):
        tst = update < (train_cfg.num_updates // train_cfg.tst_r)

        # add eval every ... (train_cfg.eval_every)

        update_loss, grad_norm = train_update(
            update,
            model, 
            train_cfg, 
            tst,
            muon_optim,
            adam_optim,
            muon_sched,
            adam_sched,
            val_sets,
            train_end,
            data,
            pos,
        )

        if train_cfg.log:
            wandb.log({
                "loss": update_loss.item(), 
                "grad_norm": grad_norm.item(), 
                "muon_lr": muon_sched.get_last_lr()[0], 
                "adam_lr": adam_sched.get_last_lr()[0],
                "tokens_seen": (update + 1) * train_cfg.seqs_per_update * train_cfg.seq_len
            }, step=update)



if __name__ == "__main__":

    model_cfg = ModelConfig()
    train_cfg = TrainConfig()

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

    torch.manual_seed(train_cfg.seed)
    torch.set_float32_matmul_precision("high")

    model = MiniK3(model_cfg)
    model.compile(mode="max-autotune")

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
    