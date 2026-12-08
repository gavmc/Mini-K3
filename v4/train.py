import torch

from config import *
from optimization.optim import init_optim
from optimization.scheduler import WSDScheduler
from model.model import MiniK3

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

    muon_optim, adam_optim = init_optim()

    init_optim(model, optim_cfg)

    muon_sched = WSDScheduler(muon_optim, muon_sched_cfg)
    adam_sched = WSDScheduler(adam_optim, adam_sched_cfg)

    