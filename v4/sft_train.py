from config import ModelConfig, SFT, SchedulerConfig, TrainConfig


if __name__ == "__main__":
    model_cfg = ModelConfig()
    sft_cfg = SFTConfig()
    train_cfg = TrainConfig()

    train_cfg.model_name = "Mini-K3_sft"

    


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