from pydantic import BaseModel, PositiveInt
from pathlib import Path

class ModelConfig(BaseModel):
    layers: int = 20
    d_model: int = 640
    heads: int = 10
    d_ffn: int = 2560
    dv: int = 64
    dk: int = 64

    vocab_size: int = 32_000
    g_min: int = -5
    dc: int = 160
    d_head: int = d_model // heads


class OptimConfig(BaseModel):
    muon_lr: float = 0.01
    muon_momentum: float = 0.95
    muon_weight_decay: float = 0.005

    adam_lr: float = 0.001
    adam_betas: tuple = (0.9, 0.95)
    adam_weight_decay: float = 0.1

    grad_clip: float = 1.0


class SchedulerConfig(BaseModel):
    base_lr: float  # needs to come from the optim config
    warmup: int = 1000
    cooldown: int = 1000
    total: int = 3000


class DataConfig(BaseModel):
    seed: int = 0
    buffer_size: int = 100_000
    split: tuple[float, float, float] = (0.70, 0.15, 0.15)
    total_tokens: int = 100_000_000

    bytes_per_token: float = 3.0
    max_file_bytes: int = 128_000
    min_int_score: int = 2
    num_threads: int = 32
    out_dir: Path = Path("sample")
    s3_bucket: str = "softwareheritage"

    def budget(self, i: int) -> int:
        return int(self.total_tokens * self.split[i])


class TrainConfig(BaseModel):
    model: str = "D150_C"
    model_name: str = "Mini-K3_25B_s6_r030"
    seed: int = 0
    tokens: int = 25_000_000_000
    seq_len: int = 2048
    seqs_per_update: int = 120
    micro_batch: int = 10
    warmup_updates: int = 1000
    cooldown_frac: float = 0.2
    eval_every: int = 500
    val_seqs: int = 240
    data_dir: Path = Path("data/tokenized/sample-25B")
    split: dict[str, float] = {"fineweb-edu": 0.70, "cosmopedia-v2": 0.15, "stack-edu-Python": 0.15}

    optim: OptimConfig = OptimConfig()

    checkpoint_every: PositiveInt = 5000
    latest_every: PositiveInt = 500

    save_path: Path = Path("runs/25B")
    
    profile: bool = False
    log: bool = True

    tst_r: float = 0.3
    tst_s: int = 6

    @property
    def num_updates(self) -> int:
        raw_tokens_per_row = self.seq_len + 1
        avg_bag_size = 1 + self.tst_r * (self.tst_s - 1)
        avg_tokens_per_update = self.seqs_per_update * raw_tokens_per_row * avg_bag_size
        return int(self.tokens / avg_tokens_per_update)

    @property
    def num_micro(self) -> int:
        return self.seqs_per_update // self.micro_batch

    @property
    def cooldown_updates(self) -> int:
        return round(self.cooldown_frac * self.num_updates)


class SFTConfig(BaseModel):
    model_name: str = "Mini-K3_general_sft"
    seed: int = 0

    pretrained: Path = Path("runs/25B/Mini-K3_25B_s6_r030_final.pt")
    data_dir: Path = Path("data/general_sft/prepared")
    save_path: Path = Path("runs/general_sft")

    sources: dict[str, int] = {
        "openthink": 43_085,
        "hermes": 275_925,
        "ultrachat": 108_640,
        "st2-everyday": 2_004,
        "st2-explore": 29_948,
        "mixed-rewrite": 53_161,
        "mixed-summarize": 94_364,
        "st2-systemchats": 29_158,
        "st2-table_gpt": 11_335,
        "st2-tulu": 29_625,
        "st2-multi_turn": 4_378,
        "st2-smol_magpie": 52_603,
        "smol-short": 184_080,
        "math": 80_686,
        "python": 123_537,
        "ultra-IF": 92_502,
        "ultra-Knowledge": 111_461,
        "ultra-Code": 76_982,
        "ultra-Math": 15_211,
        "nemo-if": 141_973,
        "nemo-chat": 50_498,
    }

    epochs: int = 1
    seq_len: int = 2048
    seqs_per_update: int = 30
    micro_batch: int = 10

    warmup_frac: float = 0.05
    cooldown_frac: float = 0.35

    optim: OptimConfig = OptimConfig(
        muon_lr=0.001,
        adam_lr=0.0001,
    )

    val_frac: float = 0.01
    eval_every: int = 100
    checkpoint_every: int = 500
    latest_every: int = 100

    log: bool = True
    profile: bool = False

    @property
    def num_micro(self) -> int:
        return self.seqs_per_update // self.micro_batch


    def prob_dist(self, used) -> dict[str, float]:
        prob = {}
        num = 0
        for k in self.sources.keys():
            num += max(0, self.sources[k] - used[k])
        for k in self.sources.keys():
            prob[k] = max(0, self.sources[k] - used[k]) / num

        return prob

    @property
    def val_offsets(self):
        offsets = {}
        for k in self.sources.keys():
            offsets[k] = round(self.val_frac * self.sources[k])

        return offsets
        


class Response(BaseModel):
    thinking: str | None
    content: str

class Message(BaseModel):
    query: str
    response: Response

class Chat(BaseModel):
    system: str | None
    messages: list[Message]





    
