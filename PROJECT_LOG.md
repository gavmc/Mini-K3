# Mini-K3 project log

Chronological record of decisions, measurements, and research for Mini-K3. Oldest first. Append new dated entries at the bottom; do not rewrite old ones. The current state of the project lives in `AGENTS.md`.

Conventions used in entries:

- **Decision**: something Gavin chose.
- **Measured**: a result Gavin ran and reported. Unless an entry says otherwise, the agent read the output but did not run it.
- **Inspected**: the agent read the source. This is not evidence that it runs.
- **Proposal**: suggested by an assistant, not adopted or tested.

Entries before 2026-11-11 were reconstructed from the earlier single-file handoff and from git history, so some dates are commit dates rather than the day the work happened.

---

## 2026-08: v1 to v3

- v1 to v3 were built and remain in the repository for reference. Commits on 2026-08-06/07 added the v3 architecture with a dense FFN, FLA kernels for KDA, MoE, and AttnRes blocks.
- Earlier checkpoint published: https://huggingface.co/gav6/mini-k3-125m-sft. Its model card reports 125.9M total / 63.3M active parameters, 2.39B pretraining tokens, then SFT.
- Observed in its sample outputs: repetition, factual errors, instruction failures, poor long responses. The cause was never isolated; no single architecture bug was established.

## 2026-09-23: v4 planned

- **Decision**: start v4 with the goal of a useful small Kimi-inspired model trained from scratch on one RTX 3090.
- Initial target: roughly 120 to 155M total parameters with MoE, 2,048-token context. Million-token context is not a goal.
- Desired behavior: instruction following, rewriting, short summarization, copying names and numbers, list constraints, clean stopping.

## 2026-09-23 to 2026-10-12: custom Triton kernels

- Recurrent KDA forward and backward kernels written (`v4/kernels/recurrent_kda.py`), plus a PyTorch chunkwise reference (`v4/kernels/chunkwise_kda.py`).
- **Inspected**: recurrent backward consumes the real `[B,T+1,H,dk,dv]` state history, supports an optional final-state gradient, and returns five input gradients plus the initial-state gradient. It launches one program per batch/head over the whole value dimension, which avoids partial value-tile reductions. Forward uses value tiles of 32.
- **Inspected**: the chunkwise file is a PyTorch reference (FP32, triangular solves, handles short final chunks and empty sequences), not a Triton training kernel.
- **Inspected**: `v4/kernels/tests.py` compares manual and Triton backward against autograd at `B=1,T=256,H=8,dk=32,dv=64`, FP32, `rtol=atol=1e-4`. No passing run was recorded.
- Lessons noted while debugging the backward kernel: test against real recurrence history, not random history; value tiling creates partial reductions for dq/dk/dg/dbeta that must not race or be dropped; load pointers before arithmetic; BF16 output rounding can turn tiny FP32 differences into one-ULP differences.

## 2026-10-16: move to FLA for training

- **Decision**: use FLA kernels for the main training path. Keep the custom Triton work as educational reference code.
- Both kernel modules still import dtype names (`dtypes`, `torch_map`, `tl_map`) that no longer exist in `v4/config.py`, so they do not run as-is.

## 2026-10-21 to 2026-10-23: full v4 model

- MLA and SwiGLU FFN added (10-21). Full model with ordinary additive residuals ran (10-23). Explicit weight init added (10-23).
- Architecture as built: groups of three KDA mixers then one gated MLA, a dense SwiGLU FFN after every mixer, separate pre-attention and pre-FFN RMSNorms, final RMSNorm, tied 32K embedding/output weights, fused linear cross-entropy.
- Init recipe implemented: normal std 0.02 for all Linear and Embedding weights, RMSNorm gains one, and std `0.02/sqrt(2*layers)` for `KDA.o_proj`, `MLA.o_proj`, `FFN.down`. KDA decay parameters and convolution init are left alone. This is an experimental recipe, not shown to beat PyTorch defaults.
- **Inspected** at the time: the tied embedding/output parameter was initialized twice. Fixed later (see 2026-11-02).
- A `[1,5]` input producing `[1,5,32000]` logits was observed. That confirms shapes only.

## 2026-10-26 to 2026-10-31: optimizer and scheduler

- Educational Muon written (10-26): `newton_schulz`, `muon_update`, `CustomMuon`. Not used for training.
- `init_optim` added (10-29), returning PyTorch `Muon` and `AdamW`. Embeddings, convolutions, and vectors go to AdamW; other matrices go to Muon.
- `WSDScheduler` added (10-30): linear warmup, constant phase, `1 - sqrt(progress)` cooldown, zero at and after `total`.
- A CPU-only scheduler check reportedly passed (warmup/stable/cooldown values, multiple groups, zero-length phases, post-total clamp). That revision had phase validation; validation was removed afterwards. Not reproduced by an agent.

## Undated, before 2026-11: environment problem

- Gavin reported: Python 3.12 on native Windows, torch 2.5.1+cu124, Transformers 5.19.0, FLA 0.5.2, triton-windows 3.7.1.post27. Import failed because Transformers called `torch.accelerator`, which that torch lacks. Later AutoModel/GenerationMixin errors were wrappers around the same root error.
- **Proposal**: a fresh environment with a compatible Torch/Triton pair (Torch 2.12/2.13 with Triton 3.7 per the triton-windows table). Do not monkeypatch `torch.accelerator`. A successful reinstall was never explicitly reported, though benchmarks ran afterwards.
- W&B billing screenshot showed Training usage `$0 / $1000` with a $2.70/GPU-hour tooltip. It is unknown whether that is credit or a spending cap. Do not budget it as free pretraining compute.

## 2026-10 to 2026-11: scope and research discussions

Size and scope:

- **Decision**: widen candidates to roughly 150M, 300M, and 500M, with a dense FFN baseline before testing MoE.
- **Decision**: working main-run target of about 20B pretraining tokens, pilots additional unless budgeted otherwise.
- Eight candidates defined (analytical parameter estimates; all use `dk=dv=d_head=64`, heads `d_model/64`, `dc=d_model/4`):

| ID | Width | Pairs | Heads | FFN width | Approx. total M |
| --- | ---: | ---: | ---: | ---: | ---: |
| D150 A | 512 | 28 | 8 | 2304 | 151.3 |
| D150 B | 576 | 24 | 9 | 2304 | 152.6 |
| D150 C | 640 | 20 | 10 | 2560 | 158.4 |
| D300 A | 640 | 40 | 10 | 2560 | 296.3 |
| D300 B | 768 | 28 | 12 | 3072 | 302.2 |
| D300 C | 896 | 20 | 14 | 3584 | 298.3 |
| D500 A | 896 | 36 | 14 | 3584 | 514.1 |
| D500 B | 1024 | 28 | 16 | 4096 | 525.5 |

- **Proposal**: ablations, one at a time rather than a full grid: ordinary vs Block AttnRes; dense vs small MoE; pure KDA vs 3:1 vs 1:1 hybrid; latent width; value-head width; SwiGLU vs alternatives.
- **Proposal**: pilot order of correctness, then throughput/memory, then about 100M-token architecture pilots, then extend the strongest toward 500M tokens, then pick a main run. Short pilots can mis-rank long runs.

Research read (paraphrased; none of it is tested on Mini-K3):

- Kimi K3 §2.2 and the Attention Residuals paper: AttnRes is learned attention across depth, not a long-context mechanism. Table 2, in a 3:1 KDA/MLA MoE hybrid at 8,192 context:

| Active params excl. embeddings | Baseline loss | Block AttnRes | Full AttnRes |
| --- | ---: | ---: | ---: |
| 194M | 1.931 | 1.909 | 1.899 |
| 296M | 1.829 | 1.809 | 1.804 |
| 528M | 1.719 | 1.693 | 1.692 |

  Token budgets were 38.7B, 62.1B, 119B. Those are active MoE sizes, not total dense sizes. The paper's fitted 1.25x compute advantage is not a measured 3090 speedup. If implemented, initialize pseudo-queries to zero as the paper specifies.
- MobileLLM: supports trying deeper, thinner sub-billion dense transformers. Does not show that narrower is better for a KDA hybrid.
- Xiong et al.: pre-norm is a sound optimization baseline. Not a reason to drop warmup.
- SmolLM2: relevant for small-model data and recipe design. MiniLLM: distillation is another possible route, not implemented.
- LR schedules. *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*: constant LR plus cooldown can match cosine; `1 - sqrt(progress)` beat linear cooldown; benefit levelled off around 20% cooldown; the best constant-LR peak was about half the cosine peak in the cited comparison. MiniCPM: WSD gives reusable pre-cooldown checkpoints. WSqD (July 2026): inverse-square-root stable phase, a later candidate. *Pre-training LLM without Learning Rate Decay Enhances Supervised Fine-Tuning*: constant-LR checkpoints fine-tuned better in its 1B/8B experiments.
- Initialization: `nn.Linear` defaults are uniform `+/-1/sqrt(fan_in)`. Fixed std 0.02 changes narrow bottlenecks strongly. PyTorch defaults remain a legitimate baseline to compare against.
- Decay init: `dt_bias` uses an inverse softplus of log-uniform dt in [0.001, 0.1], but the gate is a sigmoid. With `a_log=0` and `z=0`, `g = -5*(1-exp(-dt))`, about -0.005 to -0.476, so retention starts around 0.995 to 0.621. dt is therefore not the initialized log-decay magnitude.
- Muon scaling: PyTorch `Muon` with `adjust_lr_fn=None` multiplies LR by `sqrt(max(1, A/B))` for an `[A,B]` matrix; `"match_rms_adamw"` uses `0.2*sqrt(max(A,B))`. These are different recipes, and equal numeric Muon/AdamW LRs do not mean equal update sizes.

Proposals from those discussions (not adopted):

- Main-run schedule: linear warmup over about 0.5% of tokens (100M of 20B), hold separately tuned peaks to 16B, then `1 - sqrt(progress)` cooldown over the final 20% to zero. A 1% LR floor is an untested alternative.
- Schedule comparison: tune peaks first; compare warmup+cosine against WSD at equal tokens; save a full checkpoint before cooldown and branch cooldown variants from it; keep pre-cooldown checkpoints for extensions; compare stable vs cooled checkpoints after the same small SFT.
- Scheduler guards: integer phases, `total > 0`, `warmup + cooldown <= total`, finite nonnegative peak.

Sources consulted:

- Kimi K3: https://arxiv.org/html/2607.24653v2
- Attention Residuals: https://arxiv.org/abs/2603.15031 and https://github.com/MoonshotAI/Attention-Residuals
- Kimi Linear: https://arxiv.org/abs/2510.26692
- MobileLLM: https://arxiv.org/abs/2402.14905
- SmolLM2: https://arxiv.org/abs/2502.02737
- MiniLLM: https://arxiv.org/abs/2306.08543
- Pre-norm (Xiong et al.): https://arxiv.org/abs/2002.04745
- FLA: https://github.com/fla-org/flash-linear-attention
- GPT-2 residual init: https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
- PyTorch Linear init: https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html
- PyTorch Muon: https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html
- CUDA timing/memory: https://docs.pytorch.org/docs/stable/notes/cuda.html
- AMP: https://docs.pytorch.org/docs/stable/amp.html
- torch.compile tutorial: https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html
- triton-windows: https://github.com/triton-lang/triton-windows
- PyTorch versions: https://pytorch.org/get-started/previous-versions/
- W&B pricing: https://site.wandb.ai/pricing/ and https://www.coreweave.com/forge-pricing/post-training
- LR cooldown comparisons: https://arxiv.org/html/2405.18392v3
- MiniCPM / WSD: https://arxiv.org/html/2404.06395v3
- WSqD: https://arxiv.org/html/2607.10959v1
- Schedule and downstream SFT: https://arxiv.org/html/2603.16127v1
- PyTorch scheduler source: https://github.com/pytorch/pytorch/blob/main/torch/optim/lr_scheduler.py

## 2026-11-02: optimizer fixes, W&B smoke test, throughput sweeps, shortlist

Fixes and settings:

- `OptimConfig` defaults set to Muon LR 0.01, AdamW LR 0.001, momentum 0.95, betas (0.9, 0.95), clip 1.0, zero decay. Provisional starting values, not tuned.
- `init_optim` changed to ordered lists, skips the tied `output` weight, and puts `_no_weight_decay` vectors in a no-decay AdamW group.
- Tied-weight double initialization fixed with an identity check in `init_weights`.
- Gavin reported completing a config check and correctness checks. Their outputs were not inspected by an agent.
- **Decision**: work order of optimizer LR settings, then throughput/memory sweep, then data and learning experiments.

W&B smoke test (local run `w4uci0jl`):

- **Measured**: 50 updates on seven next-token targets, loss 10.3599 to 0.5444. Shows the model can fit one tiny sequence and that logging works. The run stayed inside scheduler warmup; printed gradient norms were pre-clipping.

Earlier laptop numbers (RTX 4060 Laptop GPU, B=1, T=2048, older 25-step script): 1864.9, 1409.4, 2920.6 tokens/sec. Too noisy to rank anything.

Eager full sweep (desktop, 5 warmup + measured updates, T=2048, BF16 autocast, Muon + AdamW, synthetic tokens; saved in `v4/tests/throughput/throughput-non-compile.md`). Fastest successful batch per candidate:

| Candidate | Batch | Tokens/sec | Peak allocated GiB | Peak reserved GiB | Ideal 20B-token days |
| --- | ---: | ---: | ---: | ---: | ---: |
| D150_A | 8 | 18,952.7 | 22.88 | 23.23 | 12.2 |
| D150_B | 8 | 21,498.5 | 21.34 | 21.71 | 10.8 |
| D150_C | 8 | 23,084.0 | 19.98 | 20.43 | 10.0 |
| D300_A | 4 | 9,561.0 | 21.11 | 21.36 | 24.2 |
| D300_B | 4 | 11,051.5 | 18.39 | 18.62 | 20.9 |
| D300_C | 4 | 13,023.7 | 15.78 | 16.18 | 17.8 |
| D500_A | 2 | 5,391.8 | 16.58 | 18.45 | 42.9 |
| D500_B | 2 | 5,790.9 | 15.29 | 16.32 | 40.0 |

- D150 ran at batches 1, 2, 4, 8. D300 ran at 1, 2, 4 and hit OOM at 8. D500 ran at 1, 2 and hit OOM at 4 and 8.
- Within each size, the wider/shallower candidate was faster and used less memory.
- An outside reviewer worried the sweep used a fixed `dc=144`. It did not: every JSON entry sets `dc=d_model//4`.

First compiled sweep (`throughput-compiled-1.md`):

- All combinations ran in one process and hit `recompile_limit (8)` warnings, so later results likely include eager fallback. Not a fair comparison. Its D300_C batch 8 OOM was overturned by the follow-up below.

Compiled follow-up, one model and batch per process (`throughput.md`):

| Candidate | Actual parameters | Batch | Tokens/sec | Peak allocated GiB | Peak reserved GiB | Ideal 20B-token days |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D150_B | 152,893,890 | 8 | 23,389.4 | 16.75 | 17.13 | 9.9 |
| D150_B | 152,893,890 | 10 | 25,364.6 | 20.92 | 21.83 | 9.1 |
| D150_C | 158,661,750 | 8 | 25,087.4 | 15.73 | 16.16 | 9.2 |
| D150_C | 158,661,750 | 10 | 26,829.3 | 19.78 | 20.24 | 8.6 |
| D300_C | 298,734,066 | 4 | 13,783.7 | 12.81 | 13.31 | 16.8 |
| D300_C | 298,734,066 | 8 | 17,258.9 | 22.59 | 22.95 | 13.4 |

- D150_B and D150_C both hit OOM at batch 12. Batch 11 was not tried.
- D150_C batch 10 is about 5.8% faster than D150_B batch 10 and uses 1.14 GiB less. D300_C batch 8 needs about 55% more time than D150_C batch 10 for the same tokens.
- "Ideal days" is `20e9 / tokens_per_second / 86400`: synthetic-loop time only, excluding data loading, evaluation, checkpointing, and downtime.
- The output files do not record GPU, environment, resolved configs, or compiler logs.

- **Decision**: main-run shortlist is **D150_B, D150_C, D300_C**. No final model or recipe chosen.

## 2026-11-05: refactor and first tokenizer helper (commit `4f926bd`)

- Code moved into `v4/model/` (`model.py`, `layers.py`) and `v4/optimization/` (`optim.py`, `scheduler.py`). Benchmark and result files moved to `v4/tests/throughput/`. `v4/tests.py` removed.
- `check_config` added in `v4/util.py` and called at the start of `MiniK3.__init__`: asserts `layers % 4 == 0` and `d_head == d_model / heads`.
- Benchmark config path fixed to be independent of the working directory. Results now append to `throughput.md` instead of overwriting. The earlier finite-loss checks are no longer in the script.
- First `train_tokenizer` helper: plain BPE with `[UNK]`, Whitespace pre-tokenization, and BERT-style special tokens. Replaced on 2026-11-10.
- **Inspected** only: syntax parsing passed; the config-loading expression loaded all eight candidates. Nothing was run on GPU.

## 2026-11-10: byte-level tokenizer and dataset start (commits `6aa8296`, `37225eb`)

- `v4/tokenizer.py` rewritten as byte-level BPE: ByteLevel pre-tokenizer (`add_prefix_space=True`), ByteLevel decoder and post-processor, full byte initial alphabet, `min_frequency=2`. Special tokens in order: `<|im_start|>`, `<|im_end|>`, `<|pad|>`, `<|endoftext|>`, `<think>`, `</think>`.
- `v4/data/download.py` started: opens streaming handles to `HuggingFaceFW/fineweb-edu`, `HuggingFaceTB/smollm-corpus` (cosmopedia-v2), and `HuggingFaceTB/stack-edu` (python), plus an S3 helper to fetch stack-edu file contents. `tokenizer_sample` does not yet sample or write anything.
- `datasets` and `boto3` added to `v4/requirements.txt`.
- No tokenizer has been trained yet.

## 2026-11-11: documentation split and code review

- The single handoff file was split: `AGENTS.md` now holds only current state and instructions; this file holds history. 

- **Inspected** by Claude: `layers.py`, `model.py`, `optim.py`, `scheduler.py`, `config.py`, `util.py`, `throughput.py`, `tokenizer.py`, `data/download.py`. No code was changed or run. No correctness bug was found in the forward path, masking, tying, or schedule arithmetic. Findings are listed under "Known issues" in `AGENTS.md`; the main ones:
  - The scheduler writes `cfg.base_lr` to every group and ignores the optimizer's LR. The default `SchedulerConfig.base_lr=0.005` would silently give both optimizers the wrong LR if not overridden.
  - Muon runs with zero weight decay and no warmup in the only loop that exists. Residual-output weights start very small, so warmup matters for Muon; decay for a long run is untested.
  - RMSNorm gains sit in the decayed AdamW group; harmless only while decay is zero.
  - MLA has no positional signal of its own (NoPE by design) and depends on the KDA layers before it.
- **Proposals** from the review (not adopted): add a same-size plain-attention baseline to the pilots; make the scheduler a multiplier on the optimizer's own LR; build the data path and correctness gates before more throughput work.

## 2026-11-11 (later): review fixes and next-step plan

- Gavin fixed several review items (uncommitted at the time of writing): RMSNorm gains moved to the zero-decay AdamW group; `SchedulerConfig.base_lr` default changed from 0.005 to `None`; the redundant `initialized.add` removed; `MoE.forward` given `self`; `wandb/` and `PROJECT_LOG.md` added to `.gitignore`.
- **Decision**: pretraining mix by tokens is 70% fineweb-edu, 15% cosmopedia-v2, 15% stack-edu (python).
- **Decision**: next steps are to finish the tokenizer, build a pretraining sample of about 100M tokens, then add GPU observability to find system bottlenecks.
- **Proposals** from Claude (not adopted): pull the sample by streaming with a shuffle buffer, sized by each dataset's own token-count column, then trim to the exact mix after tokenizing with the real tokenizer; store tokens as a flat uint16 file with a document-level validation split; start weight-decay pilots at Muon 0.1 and AdamW 0; make `base_lr` a required field.

## 2026-11-11 (later still): download script

- Gavin wrote `v4/prep/download.py` (replacing `v4/data/download.py`) and added `DataConfig`. `OptimConfig.muon_weight_decay` set to 0.1; `SchedulerConfig.base_lr` made a required field.
- **Measured** (read by Claude from the output files): a `total_tokens=10_000` test wrote `sample/fineweb-edu.parquet` (10 rows, 7,364 proxy tokens) and `sample/cosmopedia-v2.parquet` (3 rows, 2,013 proxy tokens). No stack-edu file exists; why is not known.
- **Inspected** by Claude: `_fetch` swallows all exceptions, so a broken S3 setup would make the stack-edu step run without ending or reporting an error.
- **Observed** by Claude on the running stack-edu step (started 13:20): one CPU core busy, 8.6 GB RAM, zero established network connections, no AWS credentials on the machine. Every S3 fetch was failing locally and being skipped by `_fetch`, so the budget could never be reached.

## 2026-11-11 (evening): S3 working, 100M-token run prepared

- Gavin added AWS credentials (IAM user with `AmazonS3ReadOnlyAccess`, loaded from `v4/.env`) and reports a small test run of all three sources worked.
- `_fetch` now lets S3 errors other than a missing file propagate. `bytes_per_token` changed to 3.0. Output directory set to `data/sample-100M`, `total_tokens=100_000_000`.
- **Inspected** by Claude before the 100M run: `v4/data/sample-100M/` is not covered by `.gitignore`. Suggested also saving document IDs, so the validation set can be kept out of the later full-size download.

## 2026-11-11 (late): 100M sample downloaded, first tokenizers

- Gavin pulled the sample with a 125M proxy-token budget into `v4/data/sample-100M/`: fineweb-edu 237 MB, cosmopedia-v2 53 MB, stack-edu-Python 24 MB (parquet). `download.py` now takes command-line options, including `--sources`.
- Gavin trained byte-level BPE tokenizers at 16K, 32K, 64K, 128K on the full sample (`v4/tokenizer/`), with `add_prefix_space=True` and no digit splitting.
- **Measured** by Claude on 2,000 training documents per source (characters per token; training data, so slightly optimistic):

| Vocab | fineweb-edu | cosmopedia-v2 | stack-edu-Python |
| --- | ---: | ---: | ---: |
| 16K | 4.25 | 4.74 | 2.99 |
| 32K | 4.55 | 5.11 | 3.22 |
| 64K | 4.77 | 5.32 | 3.39 |
| 128K | 4.90 | 5.43 | 3.51 |

- Round trip: every document decodes with an extra leading space; a space is also inserted after each special token. Special-token IDs are 0-5 and each encodes as one token.
- **Proposal** (Claude): keep 32K; retrain with `add_prefix_space=False` and individual-digit splitting. Reason: each doubling past 32K improves compression only 3-5% while the tied embedding grows by `vocab x d_model` parameters (64K adds about 20M at width 640) and output-layer compute grows with it.
- Retrained all four sizes with `add_prefix_space=False` (Gavin's run of Claude's check script): 2,000/2,000 documents per source round-trip exactly; compression unchanged to two decimals. Individual-digit splitting was not added.
- Retrained 32K with individual-digit splitting. **Measured** by Claude: exact round trip 2,000/2,000 per source; zero multi-digit tokens; characters per token 4.41 / 5.08 / 3.14 (fineweb / cosmopedia / stack-edu), down from 4.55 / 5.11 / 3.22. The other sizes were deleted.

## 2026-11-13: sample tokenized as uint16 and fully verified

- Gavin completed tokenization of all three downloaded parquet files using `v4/tokenizer/tokenizer-32K.json` and `tokenize_dataset(tok_file, files, path)` in `v4/tokenizer/tokenizer.py`.
- **Inspected by Codex**: each source is loaded separately, with batches of up to 1,000 text documents. `encode_batch(..., add_special_tokens=False)` produces IDs; one `<|endoftext|>` (ID 3) is appended per document. IDs are concatenated without padding or configured truncation and written with NumPy dtype `<u2` (little-endian uint16).
- Outputs are `fineweb-edu.bin`, `cosmopedia-v2.bin`, `stack-edu-Python.bin`, and `metadata.json` under `v4/data/tokenized/sample-100M/`. These are raw binary arrays without headers. Metadata stores token counts in that source order, the tokenizer path, and the EOT string. The script's main entry point can be run with `python -m tokenizer.tokenizer` from `v4`; the output directory must already exist and existing outputs are overwritten.

**Measured by Codex from the files and source parquet rows**, including appended EOT tokens:

| Source | Documents | Tokens | Bytes | Actual share |
| --- | ---: | ---: | ---: | ---: |
| fineweb-edu | 84,377 | 91,265,189 | 182,530,378 | 72.129% |
| cosmopedia-v2 | 23,319 | 17,262,193 | 34,524,386 | 13.643% |
| stack-edu-Python | 21,524 | 18,003,105 | 36,006,210 | 14.228% |
| Total | 129,220 | 126,530,487 | 253,060,974 | 100% |

- **Verification executed by Codex**: re-tokenized every source document and compared every saved ID, including each appended EOT, against its source-specific binary stream. All three matched exactly with no missing or trailing tokens. Each file size equals its metadata token count times two. Every stored ID belongs to the tokenizer vocabulary; tokenizer maximum ID is 31,999, safely within uint16. EOT counts equal document counts; no source encoding contained a literal EOT token.
- **Decode checks executed by Codex**: the first, middle, and last document of each source decoded exactly to its original text with `skip_special_tokens=False`, including Python whitespace. This was nine decoded samples, separate from the full token-by-token comparison above.
- The existing 70/15/15 target remains Gavin's decision. Actual stored shares differ because the download used proxy counts from other tokenizers or a character estimate. No trimming or source sampler was added.
- **Recommendations from Codex, not implemented**: enforce the target mix by sampling equal-length sequences from the separate source files; reserve validation documents before training; keep packing in the loader. No validation split, training loader, or attention-boundary policy exists yet. EOT separation is implemented in storage but does not itself mask attention across documents.
- Remaining metadata limitations: no dtype field, tokenizer hash, source revision, document offsets, or split information. No pre-cast ID-range check exists in the tokenization script, although the current tokenizer and saved output passed range verification. Tokenizer finalization was not declared, and model/training correctness gates were not exercised by these data checks.

## 2026-11-13: README and source references refreshed

- Updated `README.md` against the current V4 model, optimizer/scheduler, benchmark results, tokenizer, and data preparation source. Removed obsolete placeholder architecture descriptions, proposed model sizes, broken layer paths, and instructions presenting the reference kernel tests as runnable. Added the measured shortlist, verified token counts, current commands, uint16 format, and remaining training work.
- Organized `v4/sources.md` by architecture, small-model research, optimization/schedules, datasets, and tokenization/storage. Retained the original reading list and added official dataset/API references and WSD/cooldown papers. Distinguished implemented behavior, measurements, targets, and later experiments.
- Checked local Markdown link targets and code fences; no training or data files were changed.

## 2026-11-18: pilot training script and first 100M-token run (D150_C)

Script:

- **Decision**: load data with a plain `get_batch` function over `np.memmap`, rather than Hugging Face `datasets` or a PyTorch `Dataset`/`DataLoader`. The reasons discussed: the data is already tokenized and verified, about 41 KB per micro-batch is trivial load, resume needs only the update number, and every model sees identical batches.
- Gavin wrote `v4/tests/runs/sample_train.py`, with help from Claude. 40 sequences per update, as 4 micro-batches of 10 with gradient accumulation (40 divides by both 10 and 8, so D300_C can match tokens per update). 1,220 updates for 100M tokens. BF16 autocast, compiled. Validation split: the end of each source file, cut after an EOT, 240 windows per source, built by `split_source`. W&B logging of loss, pre-clip grad norm, both LRs, tokens seen, and per-source validation loss every 100 updates. Final weights saved to `v4/tests/runs/D150_C_100M.pt`.
- Schedule as run: warmup 6 updates (0.5% of 1,220, carried over from the 20B proposal), cooldown 244 (20%), total 1,220. Default `OptimConfig` (Muon 0.01, AdamW 0.001, Muon WD 0.1). Data seed 0.
- `python -m tests.runs...` first failed because `ultralytics` and `playwright_stealth` ship a top-level `tests` package in site-packages, which shadowed `v4/tests`. Fixed by adding `v4/tests/__init__.py`.
- The run's recorded git commit is `ed45096`, but `sample_train.py` was uncommitted, so that commit does not contain the code that ran.

**Measured** (W&B run `wg617mfb`, "deep-armadillo-1"; history pulled and analysed by Claude):

| Update | val mix | fineweb-edu | cosmopedia-v2 | stack-edu-Python |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 10.492 | 10.496 | 10.475 | 10.488 |
| 100 | 5.539 | 5.705 | 5.484 | 4.820 |
| 300 | 4.508 | 4.749 | 4.187 | 3.703 |
| 500 | 3.922 | 4.245 | 3.638 | 2.701 |
| 800 | 3.655 | 3.999 | 3.323 | 2.380 |
| 1000 | 3.537 | 3.887 | 3.190 | 2.253 |
| 1220 (end) | 3.346 | 3.704 | 2.961 | 2.057 |

- Initial validation loss 10.49 matches the expected value for this init. Logit std is about 0.02 × sqrt(640) ≈ 0.51, so loss ≈ ln(32000) + 0.51²/2 ≈ 10.50.
- No non-finite loss or gradient norm. The pre-clip grad norm was above 1.0 (clipping active) for the first ~45 updates, with a peak of 12.5 at update 14 just after the LR reached its peak. After that it fell steadily: about 0.70 (updates 50-99), 0.38 (300s), 0.32 (800s), 0.24 (cooldown).
- Train-loss jumps of 0.15-0.35 occur throughout, without matching grad-norm jumps. The likely cause is that batches differ in source mix, since stack-edu loss is far below fineweb loss. Inferred, not checked per batch.
- The cooldown gave a large gain: val mix fell 0.19 from update 1000 to 1220, against 0.04-0.08 per 100 updates late in the constant phase. A guess, not tested: the constant LR may be limiting progress, which makes peak-LR tuning worthwhile.
- Train/val gap (train averaged over ±10 updates): +0.01 to +0.03 at updates 100-200, growing to +0.10 to +0.16 after update 800. This fits windows being sampled with replacement, which makes repeats increasingly common (about 0.77-0.89 epochs per source by the end). Inferred, not proven.
- Throughput: 2.71 s per update = about 30,200 tokens/s in steady state, faster than the 26,829 tokens/s benchmark at batch 10. The likely reason is one clip and optimizer step per 4 micro-batches instead of one per batch. An evaluation pass took about 14 s; 14 evaluations add about 3 minutes. Time to first update was 230 s (two compiles plus the first evaluation). Total runtime 3,575 s.
- System (W&B system metrics, after the first 10% of the run): GPU utilisation averaged 96%, with dips during evaluation. GPU memory in use was about 23.8 GB of 25.8 GB (all processes). Host CPU was about 14%, and the process used about 2.7 GB RAM. Data loading was not a bottleneck.
- At 30,200 tokens/s, 20B tokens would take about 7.7 ideal days for D150_C, excluding evaluation and downtime.

## 2026-11-21 Pilot training configuration

The pilot now reads sampling, batch sizes, optimizer settings, and schedule lengths from `TrainConfig`. The default warmup is 100 updates. The November 18 run used six.

## 2026-11-20 to 2026-11-22: run review, pilot changes, profiling (with Claude)

Re-analysis of run `wg617mfb` (**Measured**: Claude parsed the `.wandb` record file and the CSV exports):

- Every validation value in the 2026-11-18 table matches the run record.
- Warmup was 6 updates, as configured. Logged LRs are post-step values (the LR for the next update). Update 0 ran at 1/6 of peak, and update 5 was the first at full peak. A remark during the review that warmup was 4 updates came from misreading this and is withdrawn.
- Correction to the 2026-11-18 throughput figure: median 2.559 s per update (about 32,000 tokens/s) excluding evaluation; mean about 2.74 s per update (about 29,900 tokens/s) including the 14 evaluations. The earlier 30,200 tokens/s is effectively the including-evaluation figure. Training-only time for 20B tokens is about 7.3 days, not 7.7.
- Pre-clip grad norm was above the 1.0 clip for roughly the first 30-45 updates, peaking at 12.45 at update 14. Only two updates after update 100 exceeded twice the median (101 and 445, both about 0.78).
- The per-update spread of train loss stayed at about 0.11-0.12 from update 600 to the end, including the final 120 updates where the LR is near zero. So the train-loss noise comes from batch composition, not from update size.
- Val mix by update: 3.655 (800), 3.613 (900), 3.537 (1000), 3.412 (1100), 3.349 (1200), 3.346 (1220). Cooldown gave about 0.10-0.13 more than extrapolating the late constant-phase trend. That is normal for WSD and says nothing either way about whether the peak LR is right.
- Train loss averaged over the last 50 updates was 3.220, against final val mix 3.346. This fits windows being sampled with replacement.

Proposals and assessments from discussion (not adopted unless marked):

- LR: the early spike fits a warmup that was far too short, not peaks that are too high. Fix warmup first, then halve each optimizer's peak separately and compare after cooldown at equal tokens. Lowering both peaks now would hide which optimizer, if either, is the problem.
- Per-layer embeddings: hold off. A Gemma 3n-style table (256 dimensions per pair, 20 pairs) is about 164M parameters for D150_C, more than the model itself, plus about 2.4 GiB of AdamW state. Gemma 3n uses it to save on-device memory, which does not apply to training on a 3090. In the LongCat embedding-scaling paper, per-layer embeddings underperformed a parameter-equivalent n-gram embedding at 790M activated parameters. Value embeddings in the MLA layers (from the modded-nanogpt speedrun lineage), zero-initialized, are the preferred variant if this is ever tried, as one ablation.
- Loss targets: convert to bits per character when comparing tokenizers. At update 1000, about 1.27 (fineweb-edu), 0.91 (cosmopedia-v2), 1.03 (stack-edu). Rough guess for the 20B run: fineweb-edu val about 2.8-2.95 in this tokenizer's units. This was converted from a public GPT-2 124M FineWeb-Edu run (3.077 at 7.3B tokens) using an assumed GPT-2 tokenizer ratio of about 4.6 characters per token; the ratio was not measured. Better approach: score GPT-2 124M and SmolLM2-135M on the same validation documents in bits per byte, and fit L(D) from D150_C runs at about 100M, 300M, and 1B tokens.
- Expected outcome at 20B tokens (rough estimate): around GPT-3 Small level on standard benchmarks, about 20-35% of the way from GPT-2 124M to SmolLM2-135M on a log-token scale. For example HellaSwag about 31-34, against 29.5 for GPT-2 124M and 42.1 for SmolLM2-135M. Run all models in one evaluation harness before relying on any of this.
- Sequence length: keep 2048. Mean tokens per document are about 1,082 (fineweb-edu), 740 (cosmopedia-v2), and 836 (stack-edu), so longer windows mostly pack more unrelated documents. Document masking (KDA `cu_seqlens` and a block-diagonal mask for MLA) matters more than the length itself.
- Possible research direction, raised by Gavin, not decided:
  - **Long context:** reach at least 32K-64K with the small hybrid. Published continued-pretraining budgets are 0.5-5B tokens for 7B models at 128K (Fu et al.) and 20B tokens at 64K plus 20B at 512K for ProLong-8B. Those results assume ability built up by large-scale pretraining, which a 150M model may not have.
  - **Sketch for D150_C:** after the 2K main run, continue on about 1-2B tokens at 16-32K, then 0.5-1B at 64K, optionally 0.2-0.5B at 128K, with short-context SFT. Training past the evaluation length helps (ProLong). Estimated throughput is about 15K tokens/s at 32K, 10K at 64K, and 6K at 128K, with activation checkpointing from 64K up. Long documents (books, code repositories) are the main cost; document masking is a prerequisite.
  - **Research runs:** compare the hybrid with a same-size RoPE transformer; NoPE vs partial-RoPE MLA; the KDA:MLA ratio; checkpoints at several extension token budgets; one smaller model size. Cheap first check: extend the 100M pilot and a plain-transformer pilot by about 200M tokens at 16K, and compare passkey and MQAR accuracy by position.
  - **Distillation:** Qwen3.5-9B uses a 248,320-entry vocabulary, so logit distillation into the 32K tokenizer is impractical. A 9B teacher's forward pass also costs about 18× the student's training cost per token. Teacher-generated SFT and long-context synthetic data is feasible (9B in FP8 or 4-bit; 27B in 4-bit; vLLM through WSL2, or llama.cpp natively). Check Qwen's license before releasing any distilled weights.
- Possible project framings, discussed but none chosen: a small-scale study of hybrid linear attention; a readable reference implementation of a Kimi-style hybrid; a documented single-3090 training recipe; a narrow structured-extraction model.
- Code structure: keep Pydantic configs and add `TrainConfig` (adopted, `1b7ad87`). Proposed: plain functions with no module-level globals, plus a small `TrainState` dataclass for save and load. No trainer class until a second training mode exists.

Pilot script changes (Gavin's working copy, reviewed by Claude; not committed as of 2026-11-22):

- `torch.manual_seed(train_cfg.seed)` before building the model. Model init had been unseeded.
- Micro-batch loss weighted by `len(micro) / seqs_per_update`. `evaluate` weights each micro-batch by its size.
- Training loss accumulated as a GPU tensor, with one `.item()` per update instead of four.
- `profile` and `log` switches; `torch.set_float32_matmul_precision("high")`.
- Issues found in review, status unknown: the in-loop evaluation was not gated by `log`; a profile run did not stop after the profiler schedule; a profile run would overwrite `tests/runs/D150_C_100M.pt`. An earlier version's profiler schedule had defaulted to `repeat=0` (traces every 8 updates for the whole run) and the profiler was created without `start()`. Both were fixed before the profile below was taken.

Profiling (**Measured** by Gavin; read by Claude): `torch.profiler`, 3 active updates, D150_C, 40 sequences per update.

| | GPU time / update | Muon step | Fused cross-entropy per call | KDA backward / update |
| --- | ---: | ---: | ---: | ---: |
| Before TF32 | 2.369 s | 227 ms | 67.1 ms | 255 ms |
| After TF32 | 2.291 s | 251 ms | 59.6 ms | 249 ms |

- GEMMs (`aten::mm` plus `addmm`) are about 56-57% of GPU time. All the major GEMM kernels are BF16 tensor-core kernels.
- Before TF32, `cutlass_80_simt_sgemm` kernels (FP32 on CUDA cores, about 6.15 ms each) were the cross-entropy weight-gradient accumulation (**Inspected** in FLA 0.5.2: `accumulate_grad_in_fp32=True`, `torch.addmm(..., out=dw)` with an FP32 `dw`, 8 chunks of 2,560 tokens; autocast does not apply to ops with `out=`). The tied weight is an FP32 parameter, so `accumulate_grad_in_fp32=False` would not change this. TF32 removed these kernels and saved about 3.3% of GPU time per update.
- **Inspected** in FLA 0.5.2: `fused_linear_cross_entropy_forward` calls `.item()` every call (a GPU sync), and FLA wraps `causal_conv1d_fwd`, `chunk_kda`, and the cross-entropy forward in `torch.compiler.disable`.
- **Inspected** in PyTorch source: `torch.optim.Muon` casts to BF16 for Newton-Schulz, loops over parameters one at a time, and rejects `foreach`.
- Graph-break log (`TORCH_LOGS=graph_breaks,recompiles`, **Measured** by Gavin): the breaks occur inside the loops of `MiniK3.forward` (model.py line 49) and `Block.forward` (layers.py line 219), so Dynamo skips both frames and runs them eager, and compiles child calls separately. The profile's compiled regions match this: 180 calls per region (15 KDA layers × 4 micro-batches × 3 updates) and 240 for FFNs. The recompiles seen were `grad_mode` changes, an einops backend guard, and FLA's shared decorator wrapper (`4/2`). None hit the limit.
- Estimated remaining gains (not measured): batched Muon Newton-Schulz 4-7%; sublayer-level `fullgraph=True` compilation 2-5%, mostly from fusing residual adds. FLA kernel tuning is likely small, since KDA backward is about 11% and its kernels are already autotuned. The card sits at its 350 W power limit, so an undervolt could add a few percent but must be checked for stability.
- Tools suggested: CUDA-event timing per phase, `torch.profiler` with Perfetto, `TORCH_LOGS`, Nsight Systems, Nsight Compute (needs GPU performance counters enabled in the NVIDIA Control Panel), `TRITON_PRINT_AUTOTUNING=1`, `triton.testing.do_bench`, and `nvidia-smi dmon`.

Repository state on 2026-11-22: `.gitignore` now ignores `data/` (which covers `v4/data/sample-100M/`) and no longer ignores `PROJECT_LOG.md` at the root, but `PROJECT_LOG.md` is not committed yet. The last `.gitignore` line, `tests/models/PROJECT_LOG.md`, appears to be two entries joined by a missing newline.
## 2026-11-23: batched CustomMuon

- Updated CustomMuon and selected it in init_optim for the pilot and throughput benchmark. Within each optimizer group, matrices of matching shape, device and dtype run Newton-Schulz in batches of up to eight. Each parameter keeps its own momentum buffer. Matrix normalization, LR adjustment, and decay follow stock PyTorch Muon.
- Checked four updates against stock Muon on CPU and RTX 3090 using square, tall, and wide matrices, missing and zero gradients, decay, and both Nesterov settings. Momentum buffers and weight changes matched exactly on these small cases.
- Measured on RTX 3090 using all 210 D150_C Muon parameters with synthetic gradients. The largest first-step difference relative to the stock update norm for one matrix was 1.33%. Across ten synchronized optimizer-only timings per implementation in alternating order, medians were 63.4 ms batched and 153.6 ms stock. Full training throughput, peak memory, and learning curves with batched Muon are unmeasured.

## 2026-11-23: profiler-off Muon throughput comparison

- Added `v4/tests/muon_test.py` and extracted `train_update` from the pilot so both execute the same update. Each optimizer starts from the same seed and reads the same real training windows. CUDA is synchronized at the boundaries of the timed block. Logging, evaluation, profiling, and checkpoint writing are disabled for the comparison.
- Measured on RTX 3090, compiled D150_C, 40 sequences of 2,048 targets per update at micro-batch 10. Five warmup updates followed by twenty timed updates per optimizer. Stock ran first at 2.492 s/update (32,875 tok/s), then batched at 2.399 s/update (34,148 tok/s), +3.87% throughput. Both peaked at 20.40 GiB allocated during measurement. This was one paired run.

## 2026-11-23: full shape groups and foreach Muon

- CustomMuon now takes 2-D parameters, processes each full group of matching shapes, devices and dtypes, and uses foreach for momentum, Nesterov interpolation, weight decay and updates. The vector fallback was removed.
- Checked constructor rejection of 1-D and 3-D inputs. Compared three CUDA steps on all 210 D150_C Muon matrices against stock Muon with both Nesterov settings, missing and zero gradients, and weight decay. Momentum buffers matched exactly. The largest per-matrix L2 difference relative to the stock weight change was 1.34%.
- Measured D150_C on RTX 3090 with the pilot settings and the profiler off. Five warmups and twenty timed updates per optimizer, run in order: stock 32,760 tok/s (2.501 s/update), full groups with foreach 34,200 (2.395 s), previous chunks of eight 33,204 (2.467 s). All three showed 20.43 GiB peak allocated in that session. One run per implementation; the size of the advantage over chunking needs repeated measurements.

## 2026-11-24: matched 100M-token pilots on the RTX 3090

**Measured by Gavin, read by Codex from the November 23-24 local W&B histories.** Each model saw the same sampled windows and fixed validation split with seed 0. All ran 1,220 updates of 40 sequences at context 2,048 (99,942,400 target tokens), with batched Muon + AdamW, peaks 0.01 and 0.001, 100 warmup updates and 244 cooldown updates. Evaluation used the 70/15/15 source weights. Training tok/s uses the median interval between logged updates after startup, excluding evaluation updates. Runtime is W&B elapsed time.

| Model | W&B run | Micro-batch | FineWeb-Edu | Cosmopedia | Stack-Edu Python | Val mix | Training tok/s | Runtime |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D150_C | `jo8mrvmc` | 10 | 3.7111 | 2.9679 | 2.0688 | 3.3532 | 34,282 | 52m 53s |
| D150_B | `swtereb1` | 10 | 3.7282 | 2.9865 | 2.0853 | 3.3705 | 33,086 | 57m 47s |
| D300_C | `lcvrxp50` | 5 | 3.6519 | 2.8896 | 2.0172 | 3.2923 | 20,151 | 1h 29m 40s |

- D150_C led D150_B at every post-initialization evaluation and finished 0.0173 lower on the mix. The November 18 D150_C run is a separate comparison: six warmup updates, unseeded model initialization and stock Muon. Its final mix was 3.3456.
- D300_C finished 0.0609 lower than D150_C at equal tokens. At about 30 minutes, both were in the constant-LR phase: D150_C had reached 3.7472 at update 700, D300_C 4.1884 at update 400. D300_C first logged a loss below D150_C's final 3.3532 at update 1,200 (88 minutes).
- D300_C attempt `9qdylpyc` used micro-batch 8 and logged one completed update. The traceback shows an FFN forward allocation of 112 MiB failed with 23.06 GiB allocated by PyTorch. The successful run accumulated eight micro-batches of five sequences. All three final state dicts are present in `v4/tests/models/`.
- **Projection from measured rates:** 20B tokens would take about 6.75 training-only days for D150_C or 11.49 for D300_C, a difference of 4.74 days before evaluation, checkpointing and downtime. These pilots measure one seed and 100M tokens per candidate.
- **Recommendation from Codex:** use D150_C on the single 3090 given Gavin's concern about the extra training time. D300_C remains the best pilot at equal tokens. Gavin has not declared a final model or recipe.

## 2026-11-30: optional gradient checkpointing added

- `MiniK3` passes the `kda_attn`, `mla_attn`, and `ffn` checkpoint flags to each block. All default to off. Selected layers use PyTorch checkpointing with `use_reentrant=False` during training when gradients are enabled and the caller neither supplies nor requests a cache.
- Codex checked flag propagation and checkpoint routing on CPU using a stand-in for KDA. End-to-end training with FLA on CUDA is untested. Loss and gradient agreement with checkpointing disabled, peak VRAM, and throughput have yet to be measured.


## 2026-11-30: Olmicro, synthetic pretraining, and post-training brainstorming

- **Gavin:** asked for ways to match or beat Olmicro within the existing compute budget, particularly through distillation, pretraining data, and RL; explicitly said no changes for now. Later supplied a research synthesis on grounded teacher transformations and requested an AGENTS.md update. No architecture, data-mix, or training-recipe change was adopted.
- **Read by Codex:** project log, Ai2's Olmicro article, selected recipe and post-training sections of its technical report, and repository README. The report review was partial, not a training-code audit. Article: https://huggingface.co/blog/allenai/olmicro ; report: https://allenai.org/papers/olmicro ; repository: https://github.com/allenai/olmicro .
- **Assessment, not measured:** targeted usefulness on copying, grounded QA, rewriting, constraints, and stopping is a more plausible competitive objective than broad parity with the 623B-token Olmicro-275M. Distinguish base quality, post-trained usefulness, and total compute; equal tokens are not equal compute, and early constant-LR checkpoints have not received final cooldown.
- **Research supplied by Gavin:** synthesis titled "Does Replacing Ordinary Pretraining Text with Grounded Teacher Transformations Improve Unseen Task Performance After Identical SFT?" Codex read it and spot-checked SynPro, Knowledge-Instruct, FinePhrase, and IBM's CodeAlchemy account. This was not verification of every cited claim or experimental control. Evidence for gains surviving identical SFT at Mini-K3's scale remains incomplete.
- **Verified from FinePhrase's dataset card:** about 486B completion tokens generated with SmolLM2-1.7B-Instruct from FineWeb-Edu, in FAQ/table/tutorial/math formats; source text and identifiers are included; hallucination and input truncation are acknowledged limitations. The top-level `text` is the source; generated text is in `rollout_results[0].text` for single-rollout records. Source: https://huggingface.co/datasets/HuggingFaceFW/finephrase .
- **Proposed first experiment:** use existing FinePhrase before building a custom teacher-generation pipeline. Separately test replacing the 15% Cosmopedia allocation and replacing an additional slice of FineWeb-Edu. Keep architecture, token budget, schedule, and subsequent SFT fixed. Evaluate raw-text validation loss and unseen behavior before and after SFT. Tables and FAQs are hypotheses for the desired tasks, not demonstrated winners. No fraction selected and no data downloaded.
- **Evaluation requirement for such an experiment:** hold out original source documents and all their transformations together. Existing validation lacks stored document IDs, so source overlap must be resolved deliberately. A similar embedding does not establish factual accuracy or benchmark decontamination.
- **Interpretation limits:** SynPro studies limited unique organic data; effective-token multipliers against repetition do not imply equal total-compute savings here. Published synthetic fractions are experiment-dependent. The supplied synthesis does not establish universal rules for a 300-token source limit, a 20-50% blend, or instruction replay in from-scratch pretraining. Sources: https://arxiv.org/abs/2605.17849 ; https://arxiv.org/abs/2504.05571 ; https://huggingface.co/spaces/HuggingFaceFW/finephrase .
- **Additional supporting evidence:** IBM reports a CodeAlchemy-pretrained Granite 3B reaching 83.5% HumanEval after OpenCodeInstruct post-training. This supports investigating persistence through SFT, but does not establish the effect at 159M or verify every control in the supplied comparison. Source: https://research.ibm.com/blog/code-alchemy-for-synthetic-code .
- **Later proposals:** spend teacher compute on verified examples addressing measured student failures; test staged mixtures against uniform mixtures; start RL on short tasks with reliable verifiers after SFT establishes some success, and compare against training on verified successful samples at equal total GPU time. Include generation/filtering costs. Text-based correction is distinct from GKD's distribution-level feedback. Background: https://arxiv.org/abs/2401.16380 ; https://arxiv.org/abs/2306.13649 ; https://arxiv.org/abs/2502.02737 .
- Updated AGENTS.md with the undecided research direction and corrected the status of the Olmicro report review. Documentation only; no training or implementation changes.

## 2026-12-08: TST gradient accumulation with max-autotune

Gavin's 100M raw-token run failed in backward when CUDA Graph replay overwrote gradient storage. Switched v4/train.py to max-autotune-no-cudagraphs. Codex verified two consecutive D150_C TST updates on the RTX 3090 with four micro-batches of ten per update. Losses were 10.48895 and 10.48511, and pre-clip gradient norms were 3.30004 and 3.26541. The check used the training update directly with logging disabled.

## 2026-12-08: D150_C TST optimizer and bag-size pilots

Measured on Gavin's 3090 using the v4 trainer, seed 0, a 100M raw-token budget (99,827,280 actually read per run), 30% TST updates, 100 warmup updates, and 20% cooldown. AdamW decay was zero. Each run evaluated ordinary next-token loss on the same validation windows. Times are W&B elapsed.

| Run ID | Bag size | Muon LR / WD | AdamW LR | Updates | Mix at 400 | Final mix | Time |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| ildj4ft9 (Gavin's reference) | 6 | 0.01 / 0.1 | 0.001 | 488 | 4.4612 | 4.2603 | 21m 19s |
| 267zc58f | 6 | 0.004 / 0.02 | 0.0004 | 488 | 4.7708 | 4.6316 | 21m 37s |
| 4qrqlthy | 6 | 0.008 / 0.01 | 0.0004 | 488 | 4.7093 | 4.5598 | 21m 14s |
| dtl6s0dg | 4 | 0.01 / 0.1 | 0.001 | 642 | 4.4799 | 3.9704 | 27m 36s |

The two new bag-size-six runs shared peak Muon LR × WD and AdamW settings. The original recipe had both a different product and a higher AdamW LR. The bag-size-four run had 154 additional updates at equal raw tokens. At update 400 the bag-size-six reference was already ten updates into cooldown and bag size four was still at peak LR. The three new runs have separate TST-transition, stable-phase, and final checkpoints under v4/tests/models/lr_sweep.

## 2026-12-08: data prepared for a 1B raw-token pilot

Reused the first 647,680 documents of the local FineWeb-Edu 10BT shard 000_00000.parquet. Downloaded Cosmopedia and Stack-Edu Python using prep.download with 168M proxy tokens per source. Encoded complete documents with the v4 32K tokenizer and appended EOT ID 3. The three streams contain 702,002,650, 154,731,063 and 162,672,837 tokens respectively. The source paths and counts are in v4/data/tokenized/sample-1B/metadata.json.

Verified the first and last encoded document in each stream against its source text, checked token ranges, constructed the trainer's validation windows and passed check_data for 4,880 updates with a 1B budget at s=6, r=0.3. Preparation took approximately 18 minutes elapsed with FineWeb encoding overlapping the downloads. This check did not test cross-sample overlap with prior pilots.

## 2026-12-10: Muon weight-decay sweep at 400M tokens (D150_C, no TST)

**Measured.** Ran the mid arm on 2026-12-09; Ran the low and high arms on 2026-12-10 with `v4/.venv` (torch 2.13.0, FLA 0.5.2) and read all three from W&B. Settings identical except Muon weight decay: `v4/train.py`, `data/tokenized/sample-1B`, seed 0, `tst_r = 0`, 400M tokens = 4,880 updates of 40 × 2,048, Muon LR 0.01, AdamW LR 0.001 (decay 0), warmup 100, cooldown 976. Data is read sequentially, so no window repeats.

| Muon WD | η·λ·T | W&B run | Val mix @3900 (pre-cooldown) | Final val mix | FineWeb-Edu | Cosmopedia | Stack-Edu | Mean grad norm, last 50 updates | Runtime |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.025 | 1.2 | `ylabafg8` | 3.1435 | 2.9248 | 3.3001 | 2.3957 | 1.7022 | 0.19 | 3.39 h |
| 0.1 | 4.9 | `zbe6q4s5` | 3.2463 | 2.9415 | 3.3147 | 2.4244 | 1.7167 | 0.26 | 3.38 h |
| 0.3 | 14.6 | `ido7zyup` | 3.4574 | 3.0575 | 3.4232 | 2.5504 | 1.8578 | 0.47 | 3.36 h |

- Lower decay was better at every evaluation from update 500 on. The low arm's lead over mid shrank from 0.103 before cooldown to 0.017 at the end; run-to-run noise is still unmeasured (guessed about 0.01). High decay finished 0.13 worse.
- The best value is at the low edge of the grid, so the optimum may be lower still, including zero.
- No non-finite losses. All runs saved `_stable.pt` and `_final.pt`; low and high are in `v4/tests/models/lr_sweep/`, mid in `v4/tests/models/1B_test/`.
- Caveat: at 400M tokens, training reads only the first ~40% of each source file, while validation windows come from the end. In FineWeb-Edu those are different Common Crawl dumps (see the 2026-12-08 data entry). This affects all arms equally.
- Environment note: in Git Bash, plain `python` is the system Python 3.14 with torch 2.10 and no wandb; `import wandb` then resolves to the local `v4/wandb/` run folder and fails. Use `v4/.venv/Scripts/python.exe`.

## 2026-12-14: TST recovery review and 25B run planning

**Gavin's preference.** Go directly to a 25B raw-token TST run on D150_C, then run a 20B ordinary baseline when time permits. Skip the proposed intermediate comparison. Both long runs are pending.

### December 9 comparison

**Measured by Gavin, read by Codex from local W&B histories.** Both runs used sample-1B validation windows, seed 0, 4,880 updates of 40 × 2,048 positions, micro-batch 10, Muon LR 0.01 and decay 0.1, AdamW LR 0.001 and decay zero, 100 warmup and 976 cooldown updates. TST read 999,912,000 raw IDs in about 3.39 h. Ordinary training took about 3.38 h. The 2.9248 ordinary result used a different Muon decay of 0.025.

| Update | Ordinary 400M (`zbe6q4s5`) | TST 1B (`ftjn0na9`) | TST minus ordinary |
| ---: | ---: | ---: | ---: |
| 1,400 | 3.5131 | 5.7274 | +2.2143 |
| 1,500 | 3.4834 | 4.0344 | +0.5510 |
| 2,000 | 3.3956 | 3.5205 | +0.1249 |
| 3,000 | 3.3051 | 3.3480 | +0.0429 |
| 3,900 | 3.2463 | 3.2988 | +0.0525 |
| 4,880 | 2.9415 | 2.9697 | +0.0282 |

TST used bags of six for 1,464 updates, then ordinary training for 3,416. All evaluations used next-token loss. Final TST versus ordinary losses were 3.3387 vs 3.3147 on FineWeb-Edu, 2.4289 vs 2.4244 on Cosmopedia and 1.7886 vs 1.7167 on Stack-Edu Python. The gap widened between 3,000 and 3,900 before narrowing during cooldown. One seed cannot establish a crossover or explain the larger Python gap.

### Reference and transition checks

- **Reported by Théo Gigant in the [exchange Gavin shared](https://x.com/gigant_theo/status/2132400393682395578).** A 112M model benefited at 1.3B tokens. The budget convention and recipe remain unclear. He suggested short runs may lack recovery time and warned about resetting optimizer state, LR or embeddings.
- **Inspected.** Compared the [porting guide](https://github.com/bloc97/superposition/blob/main/AGENTS.md), [reference functions](https://github.com/bloc97/superposition/blob/main/snippets.py) and [270M recipe](https://github.com/bloc97/superposition/blob/main/configs/270m-20k.toml) with the v4 trainer. Both implementations average contiguous embeddings and predict the next bag. Mini-K3 reads five additional IDs per row to complete the last target bag at size six. The reference masks those targets. The published 270M recipe uses untied weights, RoPE, AdamW and 20,000 updates. Effects of Mini-K3's tied weights, KDA/MLA and Muon remain hypotheses.
- **Verified.** The loop carries the same model, optimizers, schedulers and source offsets through the switch. TST checkpoints in `v4/tests/models/1B_test/` had 210 Muon states, tied embedding/output storage and AdamW and scheduler counts of 1,464 and 3,905 respectively. Logged LRs stayed at 0.01 and 0.001 across the switch. The ordinary 0.1 decay checkpoints are in `v4/tests/models/lr_sweep/`.
- **Isolated CUDA check by Codex.** Used transition weights, bypassed the blocks and tested complete synthetic bags including a repeated ID. Fused CE plus the target-logit correction versus six averaged CEs gave 27.126331 vs 27.126331 in FP32 and 27.126822 vs 27.127277 under BF16 autocast with TF32. Relative tied-weight gradient errors were 0.000147% and 0.294%. Full-model gradient agreement and ignore masks remain untested.

### Working configuration and remaining work

- **Read from the working copy of `v4/config.py`.** `Mini-K3_25B_s6_r030`, seed 0, 120 sequences per update (previously 40), micro-batch 10, 245,760 positions per update. Muon LR 0.01 and decay 0.005, AdamW LR 0.001 and decay zero. WSD warmup 1,000, cooldown 20%, evaluation every 500 updates. The larger batch and lower decay have yet to be tested together.
- **Calculated from TrainConfig.** 40,670 updates, including 12,201 TST and 28,469 ordinary, with the last 8,134 in cooldown. This gives 9,995,059,200 model positions and 24,999,849,000 raw IDs read (about 18B then 7B). The 3.5-day TST and 7-day ordinary estimates extrapolate pilot throughput on the 3090.
- **Pending.** The configured sample-1B directory is too small. Both runs need sufficient training data and comparable validation windows. The trainer saves transition and near-cooldown state but lacks RNG capture and resume.
- **Codex proposal.** A 20B ordinary baseline processes roughly twice as many positions as the 25B TST run. For a closer compute comparison, save an additional ordinary checkpoint around 8B and branch a 2B cooldown to finish at 10B while retaining the original 20B schedule. Compare actual elapsed times as well. Gavin has not adopted this branch.

## 2026-12-14: automatic checkpoint resume

- **Gavin requested** numbered checkpoints every 5,000 updates. Rolling saves retain the configured 500-update interval. The trainer also refreshes `_latest.pt` at the TST switch, cooldown boundary and final update. For the 25B config these occur after 12,201, 32,536 and 40,670 updates. The final weights export remains separate.
- **Implemented** in `v4/train.py`. Save after the optimizer and scheduler steps. The stored update is the next one to execute. Write to a temporary file and replace the destination. Automatic resume restores model, both optimizers and schedulers, per-source offsets, Torch CPU and CUDA RNG and the W&B ID. Check configs, validation cuts, offsets and scheduler steps before resuming. Older checkpoints lack the required metadata. Use a new model name or save directory for a fresh run.
- **Verified by Codex** with `python -m tests.checkpoint_test` on the 3090. Eight eager updates of a four-layer width-128 MiniK3 with FLA, synthetic data and two micro-batches per update. Resumes from the TST milestone (2), rolling save (3), numbered checkpoint (5) and cooldown boundary (6) all read the expected next batch and matched uninterrupted final weights, optimizer and scheduler states, Torch RNG and data positions exactly. A simulated save failure left the previous rolling checkpoint readable. No online W&B run or compiled D150_C resume was tested.

## 2026-12-14: 25B training data prepared and verified

**Completed at 23:00 Eastern.** The local preparation jobs wrote Parquet files under `v4/data/sample-25B/` and headerless little-endian uint16 streams under `v4/data/tokenized/sample-25B/`. The working `TrainConfig.data_dir` points to this dataset. The 25B TST run has not started.

| Source | Encoded documents | Stored IDs including EOT | IDs before validation cut | IDs required | Spare training IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| FineWeb-Edu | 16,239,104 | 17,502,881,647 | 17,502,389,844 | 17,499,894,300 | 2,495,544 |
| Cosmopedia-v2 | 5,069,312 | 3,752,774,164 | 3,752,281,793 | 3,749,977,350 | 2,304,443 |
| Stack-Edu Python | 4,399,616 | 3,752,586,041 | 3,752,093,131 | 3,749,977,350 | 2,115,781 |
| Total | 25,708,032 | 25,008,241,852 | 25,006,764,768 | 24,999,849,000 | 6,915,768 |

- **Preparation.** The local `job.py` called `prep.download` with seed 0 and FineWeb-Edu `sample-100BT` in place of the smaller default. Source proxy budgets were 17.85B, 4.2B and 4.05B respectively. The 32K tokenizer encoded complete documents in batches of 512 with one EOT (ID 3) each. Encoding stopped once each source covered training, validation and at least 2M additional IDs. The table counts only encoded documents.
- **Recovery.** A progress check held an Arrow file open during Cosmopedia export on Windows. Recovered all 5,225,513 downloaded documents from 40 numbered shards and verified the row count before tokenization. Use logs for progress while the downloader is writing cache files.
- **Verified by Codex.** Checked all three binary lengths against metadata, EOT boundaries, validation ID ranges and capacity for 40,670 updates at 120 sequences per update with six-token bags for the first 12,201 updates. Each source reserves 240 windows of 2,049 IDs. This check did not re-tokenize the full corpus or assess document overlap.

## 2026-12-14: compiled D150_C preflight and checkpoint messages

- Each successful rolling checkpoint now prints the local timestamp, completed and total updates, save duration and path after atomic replacement. Validation searches backward in chunks of one million IDs to avoid a roughly 17.5 GB boolean array on FineWeb-Edu. All three cuts matched metadata. Checked the first and last batches, both sides of the TST transition and cooldown start against source limits.
- **Measured by Codex on the RTX 3090.** Used the real 25B streams, compiled D150_C, 120 sequences per update, micro-batch 10, W&B disabled and temporary checkpoints. Evaluated ten validation sequences per source. Peak allocation was 20.39 GiB. The 1,352,162,059-byte rolling checkpoint took 2.43 s and 2.05 s in two trials.
- **Resume check.** Rebuilt the model in the same process after one TST update. Restored weights matched the in-memory snapshot exactly. Optimizer tensors and groups, scheduler states and Torch RNGs matched the saved state. The uninterrupted and resumed second updates matched in loss, LRs and source offsets. A strict equality test on the gradient norm failed. Repeated replays from identical state also differed slightly, with maximum absolute embedding differences up to 0.00000341. The kernel responsible was not isolated. Fresh-process and online W&B resume remain untested. The long run was not started.

## 2026-12-14: pre-launch review of the 25B run

Claude read `train.py`, `config.py`, the model, the optimizers and the scheduler, and found no bug that blocks the run. The long run had not been started at the time of this entry.

- **Added by Gavin:** `train()` raises `RuntimeError` when the gradient norm is non-finite, before logging or saving. Previously a NaN update could have overwritten `_latest.pt` within 500 updates. Claude read the change and confirmed the file compiles. The error path has not been triggered in a test.
- **Measured by Claude, fresh-process resume.** Ran the `train.py` entry point on the 25B streams with W&B off, a scratch save directory and a rolling save every update. One process completed update 1 and exited. A second process loaded that checkpoint, continued at the next warmup LR (Muon 1e-5, then 2e-5) and saved update 2. Peak allocation was 20.38 GiB. This ran before the non-finite check was added, and the result was not compared with an uninterrupted run. Reconnecting to a live W&B run remains untested.
- **Full scan of the three streams:**

| Source | Maximum ID | EOT IDs | Documents | Longest run of one ID | Mean tokens per EOT, by tenth of file |
| --- | ---: | ---: | ---: | ---: | --- |
| FineWeb-Edu | 31,999 | 16,239,110 | 16,239,104 | 960 | 1,067 to 1,094 |
| Cosmopedia-v2 | 31,999 | 5,069,312 | 5,069,312 | 5,952 | 739 to 741 |
| Stack-Edu Python | 31,999 | 4,399,751 | 4,399,616 | 784 | 849 to 857 |

- File lengths match the metadata and no zero-filled blocks were found. Token frequencies barely change across each file (KL of each tenth against the whole file at most 0.0005), so the TST and ordinary phases should see similar data. The 6 and 135 extra EOT IDs probably come from literal `<|endoftext|>` text in the sources. That was inferred, not traced to documents. The scan did not re-tokenize text or look for duplicate documents.
- **Calculated:** Muon LR × decay × updates is about 2.0 for this run, against 1.2, 4.9 and 14.6 for the 0.025, 0.1 and 0.3 arms of the 400M sweep. This ignores warmup and cooldown. Decay of 0.005 with 120 sequences per update is still untested.
- **Measured by Claude:** on this machine, replacing a file that another program has open fails with `PermissionError`. Opening `_latest.pt` during a save would therefore stop the run. Use numbered checkpoints for mid-run inspection.
- **Expected, not measured:** about 3.5 days in total, with roughly the first 25 hours in TST. Ordinary validation loss should look poor until the switch at update 12,201. It was 5.73 shortly before the switch in the 1B run.
- `tests/checkpoint_test.py`, cited in the automatic checkpoint resume entry, is not in the working tree.

## 2026-12-15 — First 25B run stopped during TST

**Decision and outcome.** Gavin stopped `Mini-K3_25B_s6_r030` (W&B `cl1wsumu`) and chose to restart from scratch. The 11k model scored worse than 10k on every held-out six-token sequence tested. The cause remains unresolved. No replacement recipe was selected during this investigation.

**Run record.** D150_C, seed 0, RTX 3090, compiled FLA training, BF16 autocast, 120 × 2,048 positions per update in 12 micro-batches of 10. Each update read 84 FineWeb-Edu, 18 Cosmopedia-v2 and 18 Stack-Edu Python sequences in order. Six IDs per bag including a full shifted target bag gave 1,475,280 raw IDs per update. CustomMuon used LR 0.01, momentum 0.95 and decay 0.005. AdamW used LR 0.001, betas (0.9, 0.95) and zero decay. Global clip 1.0. The 40,670-update schedule had 1,000 warmup and 8,134 cooldown updates.

- The local W&B run started December 14 at 23:26 Eastern. Its last history row was December 15 at 22:38:29, step 11,342 (zero-based). That is 11,343 logged updates, 16,734,101,040 raw IDs and 2,787,655,680 model positions in about 23 h 12 min. The console ends with a manual `KeyboardInterrupt` inside fused CE. No non-finite gradient exception was logged. The traceback does not establish a CE failure.
- The last completed save was at update 11,000, 21:53:01 Eastern. No save covers the last 343 logged updates. The run stopped before the planned switch at 12,201, so ordinary training, cooldown and recovery after TST were never tested.
- Codex read the local W&B history and ran checkpoint diagnostics on the 3090. All interventions were in memory. The 11k snapshot came from a scratch copy after confirming the save message, with Windows delete sharing enabled during the copy. Its update, offsets and validation cuts matched expectations. Use numbered checkpoints for live inspection when available.

### Training loss and gradient norms

W&B logged the training loss on six-token bags and the global gradient norm **before** clipping. The rows below average the indicated zero-based steps. Both learning rates stayed at peak throughout the jump.

| Steps | TST loss | Mean gradient norm | Fraction above 1.0 |
| --- | ---: | ---: | ---: |
| 5,000–5,099 | 5.4871 | 0.321 | |
| 7,000–7,099 | 5.4388 | 0.487 | |
| 9,900–9,999 | 5.4744 | 0.952 | 29% |
| 10,630–10,709 | 5.4630 | 1.089 | 70% |
| 10,830–10,909 | 5.5776 | 1.149 | 83.75% |
| 11,100–11,199 | 5.5808 | 1.185 | 86% |
| 11,300–11,342 | 5.5817 | 1.271 | |

Ten-step averages locate the rise around 10,730–10,790. The loss stayed elevated through the stop. Gradient norms had been rising for thousands of updates. Ordinary next-token validation was already volatile during TST. W&B mix was 6.3141 at 8.5k, 6.4969 at 9k, 6.3301 at 9.5k, 6.4213 at 10k, 6.5331 at 10.5k and 6.5214 at 11k. Ordinary validation alone would have missed the timing of the training jump.

### Separating model changes from data difficulty

Codex replayed both checkpoints on identical inputs. To fit alongside training, diagnostics used eager inference, micro-batch 1 and BF16 block linear weights under BF16 autocast. The trainer used compiled micro-batches of 10. The ordinary evaluation reproduced each logged mix within 0.0005. All mixes use 70/15/15 weights.

| Fixed evaluation | Source | 10k | 11k | Change |
| --- | --- | ---: | ---: | ---: |
| Six-token TST | FineWeb-Edu | 5.861860 | 5.992535 | +0.130675 |
| Six-token TST | Cosmopedia-v2 | 5.237270 | 5.335193 | +0.097924 |
| Six-token TST | Stack-Edu Python | 4.086885 | 4.188723 | +0.101838 |
| Six-token TST | **Mix** | **5.501925** | **5.623362** | **+0.121437** |
| Ordinary | FineWeb-Edu | 6.720733 | 6.802500 | +0.081767 |
| Ordinary | Cosmopedia-v2 | 6.910520 | 7.084392 | +0.173872 |
| Ordinary | Stack-Edu Python | 4.532825 | 4.650167 | +0.117341 |
| Ordinary | **Mix** | **6.421015** | **6.521934** | **+0.100919** |

- Each source contributed 240 fixed ordinary windows of 2,049 IDs, reshaped in order to 40 windows of 2,049 bags of six for TST. All 120 TST sequences worsened. The two evaluations share raw data. The 11k checkpoint was worse on held-out data under the objective it was actually training on.
- For steps 10,630–10,709 and 10,830–10,909, sampled one row per source per step with row index `(13 * (step - start)) % rows_in_source`. Before the jump, weighted replay loss was 5.4653 at 10k and 5.5210 at 11k. After the jump it was 5.5075 and 5.5439. The later sample was harder for both models. The 11k model had trained on both samples, whereas 10k had seen neither. These samples cannot assign an exact share of the jump to data difficulty.
- Ten-update scans of token entropy, EOT frequency, digit share, vocabulary coverage and top-ten token share around the jump showed no obvious break across the three streams. Those summaries cannot exclude a change in content or difficulty.

### Weights and attention

From 5k to 10k, 239 of 257 state-dict entries with more than 1,000 elements grew in RMS, counting the tied embedding twice. Embedding RMS rose from 0.0732 to 0.1162. The final MLA key projection rose from 0.1712 to 0.2934. From 10k to 11k the largest relative RMS rise was in `final_norm.weight`, 3.4642 to 3.8558 (+11.3%). All checked 11k model weights were finite.

| Upper bound | 5k | 10k | 11k |
| --- | ---: | ---: | ---: |
| MLA block 0 | 607.6 | 839.0 | 895.4 |
| MLA block 1 | 488.6 | 878.9 | 899.2 |
| MLA block 2 | 502.6 | 793.9 | 813.4 |
| MLA block 3 | 447.4 | 12,179.3 | 24,161.7 |
| MLA block 4 | 828.9 | 22,779.2 | 25,441.5 |
| Output head | 128.3 | 342.4 | 403.1 |

These are spectral bounds. For each MLA head, fold the two RMSNorm gains into Q and K, take the spectral norm of QᵀK, scale by sqrt(640 × 160 / 64), then report the maximum across heads. The output bound uses the largest embedding row norm after folding in the final gain, times sqrt(640). Without gains, the largest QᵀK norm grew from 11.82 to 280.52 in block 3 and 21.81 to 483.12 in block 4 by 10k. Maximum K norms grew from 3.95 to 30.27 and 6.76 to 46.18. Projection growth accounted for most of the increase.

**Single-window probe at 10k.** Used the final FineWeb-Edu slice `[-2049:-1]`, a BF16 model and FP32 causal logits. Block and head indices are zero-based. Each query's offset is the median finite logit and spread is its maximum minus that median. Reported offsets, spreads, peak probabilities and relative top-two gaps are medians across queries.

| Head | Largest logit | Offset | Spread | Relative gap | Peak probability | Mean sigmoid gate | Distinct winning keys |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B3 H3 | 9,762.7 | 9,058 | 242.5 | 0.0005 | 0.99 | 0.036 | 21 |
| B4 H0 | 19,075.8 | 18,308 | 260.7 | 0.0009 | 1.00 | 0.139 | 16 |
| B4 H6 | 2,577.5 | 2,298 | 24.4 | 0.0004 | 0.50 | 0.241 | 41 |

A common logit offset cancels in softmax. The first two heads still showed nearly one-hot attention. Their most frequent keys were position 771 (ID 30, the digit 9 in 1994) and 1,285 (ID 1,607, “ American”). B4 H6 most often chose position 828 (“ don”). Respectively 48.4%, 20.2% and 32.7% of queries chose a key before a previous EOT. None selected EOT in this window.

Across six evenly spaced validation windows per source, B3 H3 selected digits 21.4% of the time at 10k versus 2.35% availability averaged over causal prefixes. B4 H0 selected tokens in adjective-tagged words 28.5% versus 9.1% in the 12 prose windows (NLTK English tagger, approximate). One window overlapped the original probe. The preferences varied across windows. At 11k these shares fell to 8.2% and 23.1%, while B4 H6 newline selections rose from 15.2% to 46.3%. Argmax frequencies alone cannot establish a head's function.

### Do the sharp heads explain the regression?

Codex intervened after the sigmoid gate and before MLA output projection on B3 H3 and B4 H0 together. Zeroing the two output projection column slices at 10k removed their entire contribution. At 11k the equivalent intervention zeroed the gated outputs. Mean replacement used a separate constant 64-vector per head, averaged over all positions and windows of the original model for each checkpoint and objective.

| Weighted loss | 10k | 11k |
| --- | ---: | ---: |
| Ordinary, intact | 6.421015 | 6.521934 |
| Ordinary, both zero | 6.448782 | 6.564925 |
| Ordinary, both means | 6.420378 | 6.521218 |
| TST, intact | 5.501925 | 5.623362 |
| TST, both means | 5.501273 | 5.624750 |

At 10k, replacing only B3 H3 gave 6.420780 and only B4 H0 gave 6.420738 on ordinary validation. The means came from the same windows used for scoring. Small improvements do not establish a generalization gain.

| RMS distance from mean divided by mean vector norm | Ordinary 10k | Ordinary 11k | TST 10k | TST 11k |
| --- | ---: | ---: | ---: | ---: |
| B3 H3 | 1.23% | 1.51% | 4.30% | 4.13% |
| B4 H0 | 5.55% | 5.77% | 11.53% | 12.11% |
| B4 H6 | 11.35% | 12.48% | unmeasured | unmeasured |

**Interpretation.** The first two heads supplied useful, nearly constant outputs on ordinary validation. Their position-dependent contributions explain little of the regression under either objective. This leaves open the effects of the constants themselves and how the heads affected training. B4 H6 was observed only. The results do not establish that attention saturation, output scale, clipping, the optimizer settings or TST caused the jump. An output-temperature sweep was proposed but never run. No architecture, optimizer or schedule change follows automatically from these results.

### Local evidence and restart

- The gitignored archive is `v4/runs/25B_run_1/`. It contains the numbered 5k and 10k checkpoints, the 11k rolling save, `diag11000/scratch_11000.pt`, `rms_5000_10000.txt`, `mla_argmax_10000.*` and `mla_decoded_keys_10000.csv`.
- `sink10k/` contains the 10k ablations, variability, key positions, token contexts and scripts. `diag11000/` contains `paired.csv`, `losses.json`, `weights.csv`, `data.csv`, per-head statistics, token tables and scripts. Its `history.csv` is an earlier snapshot through step 11,287. The final count above comes from rereading `v4/wandb/run-20261214_232637-cl1wsumu/run-cl1wsumu.wandb` after the interrupt.
- Archived scripts hard-code the original `runs/25B/` paths. Adapt paths before reuse to avoid mixing runs. The trainer automatically resumes a matching rolling checkpoint. At the time of archiving, the default `v4/runs/25B/` directory was absent and the config still described run 1.

## 2026-12-15 — Run 2 planning checkpoint

Gavin requested a [run 2 checklist](AGENTS.md#run-2-checklist) in the local, gitignored instructions. Required changes are MLA QK-norm, z-loss at 1e-4 after checking fused CE support, and AdamW decay on the tied embedding. Muon decay, TST fraction and document masking remain open. The plan includes monitoring about every 100 updates, a correctness test and a 400M-token ordinary pilot before launch. No implementation, test or training run was requested at this checkpoint.

## 2026-12-16 — Run 2 document isolation

Gavin kept TST at 30% of updates with bags of six, deferred the Muon decay choice and chose FLA `cu_seqlens` for document isolation. Source review confirmed per-head MLA QK RMSNorm, local fused z-loss at 1e-4 with separate logging and AdamW decay of 0.1 on the tied embedding alone.

FLA's installed ShortConvolution and chunk_kda accept packed sequences with batch size one. On the Windows laptop, PyTorch varlen_attn raised "USE_FLASH_ATTENTION was not enabled for build." A small BF16 SDPA test with a causal per-row document mask produced finite gradients. Document isolation and the handling of partial TST bags are pending.

Codex tested an in-memory KDA variant passing offsets [0, 17, 128, 129, 256] to all three convolutions and chunk_kda on the RTX 4060 Laptop GPU. Changing the first segment gave zero maximum absolute change in later outputs. A loss on later positions produced zero gradient on the first segment and finite input gradients overall.

## 2026-12-16 — MLA and FFN projection biases

Gavin enabled biases on `MLA.o_proj` and `FFN.down` and deferred a learned attention sink. In run 1, replacing B3 H3 and B4 H0 with their mean gated outputs preserved ordinary validation loss closely, while zeroing them hurt it. The hypothesis is that explicit biases could supply useful constant contributions and free heads for contextual work. The impact on head behavior, stability and loss remains unmeasured.

Codex instantiated D150_C and its optimizers on CPU. All 25 new bias vectors started at zero and appeared once each in AdamW's zero-decay group. The vocabulary projection shares the embedding weight and has no bias. The five MLA projections add 3,200 parameters and the twenty FFN projections add 12,800. Including the 640 new QK-norm gains, the model now has 158,678,390 parameters.

Document isolation is partially implemented. The ordinary boundary helper starts segments at row starts and EOT inputs. KDA packs rows and passes optional offsets to the three convolutions and the recurrent operator. Trainer and model wiring, MLA masking, TST boundary bags and end-to-end isolation checks are pending.

## 2026-12-16 — Document masking in training and validation

Gavin requested the remaining implementation. Both training phases and ordinary validation now use the same shift and boundary calculation in `train.batch_loss`. Row starts and EOT inputs reset KDA recurrence and short convolutions via packed offsets. All MLA layers share one causal same-document SDPA mask per micro-batch. Cached decoding stays separate. Historical unmasked validation losses used a different context policy.

Fixed six-token bags and source offsets are unchanged. A target bag includes tokens through its first EOT, and the corresponding input averages embeddings from its last EOT onward. The first target remains valid for fused CE. The correction averages only valid target logits, preserving equal weight per model position. This skips content between multiple EOTs in one bag. Codex checked the first million aligned bags per source and found 5,502 FineWeb-Edu, 8,096 Cosmopedia and 6,976 Stack-Edu Python bags containing EOT, none with multiple EOTs. This was a prefix sample.

On the RTX 3090, compiled TST ran out of memory at micro-batch 10 during early gradient accumulation. In a diagnostic run full Python garbage collection released about 0.92 GiB after several early backwards. Marking the offsets dynamic and collecting only generation zero each failed in separate trials. The trainer now collects after each backward during the first update following launch, resume or the TST switch. The exact source of the retained references remains open.

Codex tested compiled D150_C on the 3090 with real data, 120 rows per update and micro-batch 10. A short evaluation on ten end-of-stream windows per source and five calls to `train_update` (three TST then two ordinary) completed with finite losses and gradient norms. The second TST update took 7.87 s and peaked at 21.35 GiB allocated. The second ordinary update took 7.72 s and peaked at 21.05 GiB. Dynamo warned about recompilation in an FLA wrapper at the switch. These are single-update observations. No checkpoints or W&B runs were written. Long-run behavior and resuming with the workaround are untested.

`python -m tests.document_mask_test` passed on a small CUDA model with activation checkpointing off and on. It checks row and EOT offsets, causal mask entries, ordinary and TST agreement with unmasked loss on rows without EOT, forward and input-gradient isolation, finite parameter gradients and agreement with explicit per-bag token loss averaging through the first EOT.

## 2026-12-19 to 2026-12-20 — Run 2 progress, 20k benchmarks, cache/weight checks, SFT dataset decisions

### Run 2 live status (from Gavin's W&B screenshots)

- Run 2 (`Mini-K3_25B_s6_r030`, D150_C with MLA QK-norm, z-loss 1e-4, tied-embedding AdamW decay 0.1, `MLA.o_proj` and `FFN.down` biases, document masking, Muon WD 0.005) passed the 12,201 TST switch cleanly without Run 1's gradient-norm creep or 10.7k loss regression.
- **Measured (W&B screenshots):**
  - Step 22,796 (20,605,235,760 raw IDs seen, constant peak LR 0.01 / 0.001, cooldown starts at 32,536): train `loss` 2.53201, `z_loss` 0.0022512, `total_loss` 2.53427, pre-clip `grad_norm` 0.2125. Single expected grad-norm spike (~6.5) at the 12,201 switch, recovering immediately.
  - Step 22,500 ordinary document-masked validation: `val_loss/mix` **2.58384** (`fineweb-edu` 2.96005, `cosmopedia-v2` 2.02327, `stack-edu-Python` 1.38877).

### Pretrain benchmark harness and 20,000-checkpoint scores

- Installed `lm-eval==0.4.13` into `v4/.venv` (no existing packages modified) and added it to `v4/requirements.txt`.
- Added `v4/tests/pretrain/benchmark.py` (`MiniK3LM` subclass of `TemplateLM`, length-sorted right-padded batching, FP32 log-softmax, optional `--prepend-eot`) and `v4/tests/pretrain/tasks/arithmark3.yaml` (`AxiomicLabs/Arithmark-3.0`, `target_delimiter: ""`, `doc_to_target: "{{label}}"`).
- **Measured by Gavin on the laptop RTX 4060** using `v4/runs/25B/Mini-K3_25B_s6_r030_20000.pt` (update 20,000 / 40,670; ~4.92B model positions, 19.92B raw IDs, pre-cooldown, `--batch-size 16`). Saved to `v4/tests/pretrain/results_20000.json` and `v4/tests/pretrain/results_20000_eot.json`:

| Task | Metric | 20k default | 20k `--prepend-eot` | Stderr (default / EOT) |
| --- | --- | ---: | ---: | ---: |
| `hellaswag` | `acc` / `acc_norm` | 0.3064 / **0.3455** | 0.3087 / **0.3466** | ±0.0046 / ±0.0047 |
| `arc_easy` | `acc` / `acc_norm` | **0.5295** / 0.4739 | **0.5324** / 0.4714 | ±0.0102 / ±0.0102 |
| `arc_challenge` | `acc` / `acc_norm` | 0.2235 / **0.2679** | 0.2142 / **0.2671** | ±0.0122 / ±0.0129 |
| `sciq` | `acc` / `acc_norm` | **0.7750** / 0.6900 | **0.7890** / 0.7180 | ±0.0132 / ±0.0129 |
| `piqa` | `acc` / `acc_norm` | 0.6551 / **0.6638** | 0.6518 / **0.6632** | ±0.0111 / ±0.0110 |
| `lambada_openai` | `acc` / `perplexity` | **0.3031** / 58.18 | **0.3082** / **55.17** | ±0.0064 / ±2.28 |
| `arithmark3` | `acc` / `acc_norm` | 0.3500 / **0.3520** | 0.3560 / **0.3570** | ±0.0151 / ±0.0152 |

- Prepending `<|endoftext|>` gave modest gains on the longer-context tasks (`sciq` +1.4% `acc` / +2.8% `acc_norm`, `lambada_openai` −3.01 perplexity / +0.51% `acc`) and was roughly flat on shorter prompts.

### Gates 2 & 3, weight RMS, and MLA logit check on the 20,000 checkpoint

- **Measured** via a one-off scratch script on the laptop RTX 4060 against `Mini-K3_25B_s6_r030_20000.pt` (40-token prompt with leading `EOT_ID`):
  - **Gate 2 (FP32):** full vs. token-by-token (`fused_recurrent_kda`) `max_abs=0.0167`, `mean_abs=0.00062`, 100% argmax match; full vs. prefill-32 + decode-8 `max_abs=0.0101`, 100% argmax match; full vs. chunked (`16×3`, testing `chunk_kda` initial state and MLA offset mask) `max_abs=0.0026`, 100% argmax match. Under BF16 autocast: `max_abs=0.125` (1 ULP) across all three modes, 100% argmax match on token-by-token and prefill+decode, 97.5% on chunked.
  - **Gate 3 (prefix branching):** cloned caches matched unbranched full-sequence outputs (`max_abs=0.125` in BF16). Confirmed experimentally that reusing an uncloned cache mutates FLA's convolution cache in place (`uncloned_conv_mutated_in_place=True`).
  - **Weight RMS & MLA health (zero non-finite params):** `embedding.weight` RMS `0.0723` (vs. Run 1's `0.1162` at 10k); `final_norm.weight` RMS `1.9909` (vs. Run 1's `3.464` at 10k and `3.856` at 11k); MLA `q_norm`/`k_norm` RMS `1.81`–`2.12`; `MLA.o_proj.bias` RMS `0.061`–`0.087`; `FFN.down.bias` RMS `0.058`–`0.113`. Top 12 largest RMS parameters overall are all `KDA.dt_bias` (`4.95`–`5.09`, consistent with init).
  - **MLA attention probe (512-token passage with leading `EOT_ID`):** max causal attention logit across all 50 heads was `17.8`–`33.0` (vs. Run 1's `9,763` on B3 H3 and `19,076` on B4 H0), with active sigmoid output gates (`0.13`–`0.64`) and output `logsumexp` RMS `4.14` (implied z-loss `0.00171`). Several heads placed 20–30% average attention mass on position 0 (`<|endoftext|>`).

### SFT dataset selection and recipe decisions

- **Measured** (250 streamed examples per dataset, encoded with `v4/tokenizer/tokenizer-32K.json` to check length survival at 2,048 context and CJK character rate):
  - `HuggingFaceTB/smol-smoltalk`: p50 901, p90 1,373, 98.4% ≤ 2K, 0.0% CJK.
  - `HuggingFaceTB/smoltalk2` (`SFT` config): `smoltalk_systemchats_Qwen3_32B_think` (27,436 rows; p50 934, 94.4% ≤ 2K, 1.6% CJK) and `smoltalk_everyday_convs_reasoning_Qwen3_32B_think` (2,057 rows; p50 1,427, 95.2% ≤ 2K, 0.4% CJK).
  - `SmallDoge/SmallThoughts` (100,000 train rows): p50 962, p90 1,341, 98.4% ≤ 2K, 0.8% CJK (uses `<|begin_of_thought|>` / `<|end_of_thought|>`).
  - `nvidia/OpenMathInstruct-1` (~1.8M correct rows with many solutions per unique GSM8K/MATH question): p50 229, p90 341, 100% ≤ 1K, 0.0% CJK.
  - `project-numina/NuminaMath-TIR` (72,441 train rows): p50 688, p90 1,351, 98.0% ≤ 2K, 0.0% CJK.
- **Decisions (Gavin):**
  - Keep SFT at 2,048 context for now (skip long OpenThoughts 10k–20k traces and defer any context extension).
  - Lock in six SFT datasets (exact subsampling/mix counts TBD when writing prep scripts; deduplicate `OpenMathInstruct-1` per question and filter `is_correct == True`, drop > 2,048 tokens without truncation, and filter out CJK rows):
    1. `HuggingFaceTB/smol-smoltalk`
    2. `nvidia/OpenMathInstruct-1`
    3. `project-numina/NuminaMath-TIR`
    4. `SmallDoge/SmallThoughts`
    5. `HuggingFaceTB/smoltalk2` (`SFT` / `smoltalk_systemchats_Qwen3_32B_think`)
    6. `HuggingFaceTB/smoltalk2` (`SFT` / `smoltalk_everyday_convs_reasoning_Qwen3_32B_think`)
  - Use empty `<think>\n</think>\n` on non-thinking turns for structural consistency.
  - Mix and shuffle all sources together rather than sequential dataset-by-dataset stages.
  - Keep `CustomMuon + AdamW` for SFT. SFT scripts will be implemented by Gavin later.

## 2026-12-21 — D150_C completed 25B pretraining on one RTX 3090

**Measured by Codex from the local W&B history for `k5k2mbe3`** (`Mini-K3_25B_s6_r030`, seed 0). The run started December 17 at 17:04 Eastern and wrote final weights December 21 at 03:48. W&B recorded 297,786 seconds (82 h 43 min), 40,670 training updates and 83 evaluations. The last evaluation at 40,670 was validation only. All three sources and the mix reached their lowest logged losses there.

### Recipe and artifacts

- Checked the run ID and settings against the 40k checkpoint. Each update processed 120 × 2,048 positions, micro-batch 10. TST used bags of six for 12,201 updates, followed by 28,469 ordinary updates. Total consumption was 24,999,849,000 raw IDs including the target shift, for 9,995,059,200 model positions.
- Muon LR 0.01 and decay 0.005, AdamW LR 0.001 and tied embedding decay 0.1, global clip 1.0, 1,000 warmup and 8,134 cooldown updates. The revised model used MLA QK RMSNorm, MLA output and FFN down biases, packed document isolation and fused z-loss with coefficient 1e-4.
- Local files under `v4/runs/25B/` include numbered checkpoints through 40k, `_tst.pt` at 12,201, `_stable.pt` at 32,536, the completed rolling save and `Mini-K3_25B_s6_r030_final.pt`. Loaded the weights-only file on CPU. All 383 entries were finite and the keys matched the 40k model. Counting the tied embedding once gives 158,678,390 parameters.
- Mean time between training history rows was 7.37 s/update during TST and about 7.24–7.25 s/update during ordinary training. The combined mean of 7.28 s/update gives about 33,750 model positions/s. This estimate excludes startup, scheduled evaluation intervals and the two phase milestones. The elapsed runtime includes overhead.

### Fixed validation loss in nats per token

The trainer evaluates 240 ordinary windows per source (1,474,560 prediction positions total), with document masking and z-loss subtracted. The mix uses 70/15/15 weights. TST training loss and ordinary validation measure different objectives until the switch.

| Completed updates | FineWeb-Edu | Cosmopedia-v2 | Stack-Edu Python | Mix |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 6.80073 | 6.99701 | 4.20259 | 6.44045 |
| 11,000 | 6.44897 | 6.74329 | 3.99317 | 6.12475 |
| 12,000 | 6.73021 | 7.01977 | 4.35373 | 6.41717 |
| 12,500 | 3.26701 | 2.35971 | 1.59659 | 2.88035 |
| 15,000 | 3.05083 | 2.13918 | 1.45773 | 2.67511 |
| 20,000 | 2.97714 | 2.05054 | 1.40217 | 2.60191 |
| 30,000 | 2.92023 | 1.97565 | 1.36214 | 2.54483 |
| 32,500 | 2.91430 | 1.96682 | 1.35521 | 2.53831 |
| 35,000 | 2.83061 | 1.86613 | 1.29518 | 2.45563 |
| 40,000 | 2.75830 | 1.77455 | 1.24364 | 2.38354 |
| 40,670 | 2.75504 | 1.77050 | 1.24129 | **2.38030** |

### Stability and interpretation

- Over the same zero-based steps 10,630–10,709 and 10,830–10,909, mean training prediction loss moved from 5.3381 to 5.3456 versus 5.4630 to 5.5776 in run 1. Mean pre-clip norms were 0.172 and 0.176 versus 1.089 and 1.149. The last 100 TST updates averaged 5.3195. The sustained training jump did not recur. W&B did not record held-out bag loss for a direct replication of the run 1 diagnostic.
- All 584 TST gradient norms above 1 occurred by step 675. The first ordinary step peaked at 7.89. The first eight ordinary steps exceeded 1, then only step 19,163 did. The last 100 updates averaged 2.3268 prediction loss, 0.00130 z-loss and 0.152 pre-clip norm.
- Ordinary validation adapted quickly after the switch, reaching 2.88035 after 299 ordinary updates. The mix improved by 0.1580 from the last pre-cooldown evaluation to completion, including 0.00324 over the last 670 updates. Final weighted perplexity was 10.81. There is no late increase in these validation losses.
- **Assessment.** Use the final weights as the base-model reference for generation and SFT evaluation. Multiple changes landed together. This run cannot identify the fix for run 1 or quantify TST's advantage over ordinary training. A fair comparison would keep the model, document masks, validation split and cooldown consistent and account for both elapsed time and model positions.

## 2026-12-21 — Final base-model benchmarks and validation bits per byte

**Recorded scores.** Codex read [results_final.json](v4/tests/pretrain/results_final.json) for the completed D150_C model. The [benchmark wrapper](v4/tests/pretrain/benchmark.py) scores continuations with `lm-eval`. Values below are percentages ± one reported standard error in percentage points across 22,581 examples in seven tasks. The JSON contains task summaries only. It omits checkpoint identity and invocation flags, so the final label follows Gavin's identification of the file. The script defaults to the 20k checkpoint unless `--ckpt` is supplied.

| Task | Examples | Accuracy | Length-normalized accuracy |
| --- | ---: | ---: | ---: |
| HellaSwag | 10,042 | 33.35 ± 0.47 | 38.75 ± 0.49 |
| ARC-Easy | 2,376 | 56.94 ± 1.02 | 50.13 ± 1.03 |
| ARC-Challenge | 1,172 | 23.38 ± 1.24 | 27.73 ± 1.31 |
| SciQ | 1,000 | 84.30 ± 1.15 | 74.10 ± 1.39 |
| PIQA | 1,838 | 66.49 ± 1.10 | 66.38 ± 1.10 |
| LAMBADA (OpenAI) | 5,153 | 35.13 ± 0.67 | — |
| Arithmark-3.0 | 1,000 | 36.60 ± 1.52 | 36.90 ± 1.53 |

LAMBADA last-word perplexity was 32.66 ± 1.27, down from 75.26 at 15k. The [local Arithmark task](v4/tests/pretrain/tasks/arithmark3.yaml) uses the dataset's `train` split for multiple-choice evaluation. These are likelihood-based base-model scores. No instruction-following or contamination assessment is implied.

**Checkpoint comparison.** Raw accuracy rose on all seven tasks between 15k and the final checkpoint. The largest gain was LAMBADA (+8.09 percentage points). HellaSwag normalized accuracy gained 5.54 points. Progress was uneven. ARC-Challenge normalized accuracy was 28.33% at 30k and 27.73% at completion. From 40k to final, every raw accuracy moved by at most 0.60 points. The aggregate files do not contain per-example predictions for paired significance tests.

**Calculated by Codex from run `k5k2mbe3`.** BPB is a separate calculation using the final ordinary validation losses at 40,670, excluding z-loss. Reconstructed the trainer's EOT cuts and 240 × 2,049 windows per source. Counted bytes for the 491,520 shifted targets per source, excluding the first input of each row. Each symbol of a regular 32K ByteLevel BPE piece represents one byte. This counts partial UTF-8 sequences directly without adding replacement characters. EOT was the only special target observed. Its loss counts and its text length is zero.

| Source | EOT targets | Target bytes | Nats/token | Bits/byte |
| --- | ---: | ---: | ---: | ---: |
| FineWeb-Edu | 441 | 2,204,596 | 2.755039 | 0.886165 |
| Cosmopedia-v2 | 672 | 2,523,001 | 1.770501 | 0.497616 |
| Stack-Edu Python | 601 | 1,566,120 | 1.241292 | 0.562037 |

For each source, total bits = mean loss × 491,520 / ln(2). Weighting both bits and bytes by the training token mix gives 1,687,900.07 / 2,156,585.35 = **0.782673 BPB**. This accounts for different average token lengths across sources. The earlier pilot estimates used training characters per token.

## 2026-12-21 — Same-harness reference model comparison

**Measured on the desktop RTX 3090** in `v4/.venv` (`torch 2.13.0`, `transformers 5.19.0`, `lm-eval 0.4.13`, `fla 0.5.2`) using a `TemplateLM` wrapper over `AutoModelForCausalLM` mirroring `MiniK3LM` in [benchmark.py](v4/tests/pretrain/benchmark.py) (length-sorted right-padded batching, BF16 autocast, FP32 log-softmax, no extra BOS/EOT prepending, same seven tasks including [arithmark3.yaml](v4/tests/pretrain/tasks/arithmark3.yaml)). `lm-eval`'s built-in `hf` backend was bypassed because `accelerate` is not installed in `v4/.venv`. Batch size was 128 for GPT-2 and SmolLM, and 64 for both Olmicro checkpoints after OOM at 128 on Olmicro's 100K vocabulary. Right-pad causality checks passed (`max_abs_diff = 0.00000` in BF16 for GPT-2 and Olmicro; `2.53e-5` max / `3.71e-6` mean with 100% argmax agreement in FP32 for SmolLM-135M).

Outputs saved under `v4/tests/pretrain/refs/`: `results_gpt2.json`, `results_smollm_135m.json`, `results_smollm2_135m.json`, `results_olmicro_275m_final.json`, and `results_olmicro_275m_21b.json`. Values below are percentages (plus LAMBADA perplexity); Mini-K3 rows are read from [results_30k.json](v4/tests/pretrain/results_30k.json) and [results_final.json](v4/tests/pretrain/results_final.json).

| Model | Params (non-emb) | Tokens | HellaSwag (`acc_norm`) | ARC-E (`acc`) | ARC-C (`acc_norm`) | SciQ (`acc` / `norm`) | PIQA (`acc`) | LAMBADA (`acc` / ppl) | ArithMark-3 (`acc_norm`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `openai-community/gpt2` | 124M (~85M) | ~40B | 31.37 | 43.52 | 22.95 | 73.30 / 63.20 | 62.79 | 30.86 / 38.43 | 34.80 |
| `allenai/olmicro-275m-base` (`stage1-step0008000`, pre-cooldown) | 275M (211M) | ~21B | 34.38 | 50.63 | 26.79 | 79.40 / 71.90 | 63.82 | 30.70 / 42.16 | 36.60 |
| Mini-K3 D150_C 30k (pre-cooldown) | 159M (138M) | 22.4B raw (~7.4B pos) | 35.79 | 54.63 | 28.33 | 79.70 / 71.80 | 65.07 | 29.38 / 54.23 | 35.70 |
| **Mini-K3 D150_C final** | **159M (138M)** | **25B raw (~10B pos)** | **38.75** | **56.94** | **27.73** | **84.30 / 74.10** | **66.49** | **35.13 / 32.66** | **36.90** |
| `HuggingFaceTB/SmolLM-135M` | 135M (~106M) | 600B | 42.63 | 61.57 | 29.01 | 83.40 / 74.80 | 68.17 | 37.45 / 32.36 | 37.50 |
| `HuggingFaceTB/SmolLM2-135M` | 135M (~106M) | 2T | 43.00 | 64.39 | 29.52 | 84.20 / 78.40 | 68.06 | 42.77 / 19.06 | 38.60 |
| `allenai/olmicro-275m-base` (final) | 275M (211M) | 623B | 41.75 | 61.49 | 30.72 | 91.40 / 89.60 | 66.65 | 40.73 / 18.46 | 61.40 |

- **Pre-cooldown, token-matched vs. Olmicro-275M @ 21B:** Mini-K3 30k led on HellaSwag (+1.41), ARC-Easy (+4.00), ARC-Challenge (+1.54), and PIQA (+1.25), tied on SciQ and ArithMark-3 (within one standard error), and trailed on LAMBADA (perplexity 54.23 vs. 42.16). Data mixes differ (Mini-K3's 70/15/15 educational + Python mix vs. Dolma 3's broader web/book coverage), and Mini-K3 30k used fewer non-embedding parameters (138M vs. 211M) and fewer model positions (~7.4B vs. ~21B).
- **Final Mini-K3 vs. GPT-2 124M:** ahead on all seven tasks (+2.1 to +13.4 percentage points; LAMBADA −5.77 perplexity).
- **Final Mini-K3 vs. SmolLM-135M (600B) and SmolLM2-135M (2T):** ahead of SmolLM-135M on SciQ `acc` (84.30 vs. 83.40, matching SmolLM2-135M's 84.20), matched SmolLM-135M's LAMBADA perplexity (32.66 vs. 32.36), within roughly one standard error on ARC-Challenge and ArithMark-3, and behind SmolLM-135M by 1.68 pts on PIQA, 3.88 pts on HellaSwag, and 4.63 pts on ARC-Easy.
- **Final Mini-K3 vs. Olmicro-275M final (623B):** essentially tied on PIQA (66.49 vs. 66.65) and within 3.0 pts on HellaSwag and ARC-Challenge; Olmicro pulled sharply ahead on SciQ (91.40%) and ArithMark-3 (61.40%, +24.8 pts over its 21B checkpoint), consistent with Dolmino mid-training.
- Reference-model validation BPB on Mini-K3's 25B validation windows remains undone.

## 2026-12-21 — SFT source update

Gavin replaced NuminaMath-TIR with [OpenThink](https://huggingface.co/datasets/slmconsortium/OpenThink). Selected its default subset and train split. `SFT.sources` now stores only the dataset, subset and split in an ordered list.

## 2026-12-21 — Gavin's confirmed SFT mixture

Gavin clarified that the current plan includes both OpenThink hybrid and NuminaMath-TIR. The example targets in `SFT.sources` sum to 437,101. Custom sources have no assigned paths or splits. Availability after filtering and deduplication remains unverified.

| Source | Target examples | Purpose |
| --- | ---: | --- |
| smol-smoltalk | 250,000 | General assistant backbone |
| SmolTalk2 system reasoning | 25,000 | Instruction reasoning |
| SmolTalk2 everyday reasoning | 2,000 | Conversation |
| OpenThink hybrid | 43,101 | General reasoning |
| SmallThoughts | 25,000 | STEM reasoning |
| NuminaMath-TIR | 10,000 | Advanced math |
| OpenMathInstruct-1 | 12,000 | Math |
| Smol-Rewrite | 20,000 | Editing |
| Smol-Summarize | 15,000 | Summarization |
| Custom extraction | 20,000 | Information extraction |
| Custom constraints | 15,000 | Instruction following |
| **Total** | **437,101** | |

## 2026-12-22 — SFT source paths

Set explicit source names and output filenames in both loaders in `v4/prep/sft.py`. SmolTalk2 selects only the system reasoning Parquet shards. The mixture targets are unchanged.

## 2026-12-22 — SFT loaders

Added the remaining seven public loaders and two local JSON/JSONL loaders in `v4/prep/sft.py`. Shared message parsing preserves system prompts and multi-turn conversations. OpenThink hybrid uses the final answer line separately from the preceding trace. SmallThoughts uses its own thought and solution delimiters. OpenMathInstruct keeps the first correct nonempty solution per stripped question. NuminaMath and OpenMath solutions stay in the visible answer.

Codex tested all nine public conversions with Hugging Face first-row samples substituted for full downloads, wrote temporary Parquet files and validated the results as Chat objects. Both custom loaders wrote temporary Parquet from a local JSONL fixture. Injected duplicate and incorrect OpenMath rows were excluded. No full source exports were run. All 460,341 system fields in the existing Smol-Smoltalk export were null, while 9 of 49 sampled source rows had system prompts. Regenerate that file before training.

## 2026-12-22 — SFT tokenizer entry point

The tokenizer now passes all nine public Parquet names to `tokenize_sft` in config order. Verified the list against local files without rerunning tokenization.

## 2026-12-22 — Full SFT tokenization audit

Gavin regenerated Smol-Smoltalk and tokenized all nine public datasets. Codex re-encoded all 864,304 Parquet conversations using the 32K tokenizer and compared every retained input against disk. The 2,048-token cutoff excluded 12,130. All 852,174 retained rows matched, including per-source offsets. Verified input ranges, EOT boundaries, target equality at supervised positions and the 65535 mask elsewhere. The 1,410,799 assistant spans include the closing message token and exclude headers. Total input IDs were 661,378,272 with 474,223,994 supervised targets before shifting.

| Source | Retained | CJK flagged | Unique after screen within source | Shared with Smol-Smoltalk after screen |
| --- | ---: | ---: | ---: | ---: |
| Smol-Smoltalk | 454,320 | 405 | 453,796 | — |
| SmolTalk2 system | 25,837 | 353 | 25,484 | 0 |
| SmolTalk2 everyday | 1,965 | 13 | 1,952 | 0 |
| OpenThink hybrid | 43,101 | 15 | 43,086 | 0 |
| SmallThoughts | 95,914 | 156 | 95,758 | 0 |
| NuminaMath-TIR | 70,501 | 58 | 70,443 | 0 |
| OpenMathInstruct-1 | 12,511 | 0 | 12,511 | 0 |
| Smol-Rewrite | 53,342 | 98 | 53,244 | 25,276 |
| Smol-Summarize | 94,683 | 32 | 94,650 | 17,927 |

Screened whole formatted conversations for kana, Han and Hangul syllable ranges, including U+20000–2FA1F. Exact duplicates use full conversation hashes. Before screening, Smol-Smoltalk overlaps 25,318 rewrite and 17,935 summary conversations. Zero-based tokenized row 24,149 in SmolTalk2 system (Parquet 25,583) contains a second think block in the answer. OpenThink row 24,628 has an extra closing think tag in its reasoning. Both passed the character screen. Excluding these rows and screened examples leaves everyday 48 short and OpenThink 16 short of their respective targets without replacement. No data or mixture changes made.


## 2026-12-26 — SFT trainer (`v4/sft_train.py`) and `SFTConfig` updates

- **Decisions (Gavin):** use whole-conversation packing into fixed `seq_len + 1` (2,049) rows (never splitting conversations across rows) with existing `document_boundaries` / `document_mask` isolation; reset `CustomMuon` and `AdamW` optimizer states when starting SFT from pretrained weights; keep `SFTConfig` targeting 402,037 examples across the 9 public sources (subsampled at train time from the 852,174 retained chats on disk).
- **Config (`v4/config.py`):** Gavin added `SFTConfig` (`model_name="Mini-K3_sft"`, `pretrained="runs/25B/Mini-K3_25B_s6_r030_final.pt"`, `data_dir="data/tokenized/sft"`, `save_path="runs/sft"`, 9 public sources, `epochs=1`, `seqs_per_update=32`, `micro_batch=8`, `muon_lr=0.001`, `adam_lr=0.0001`, `warmup_frac=0.05`, `cooldown_frac=0.2`, `val_frac=0.01`, `eval_every=100`, `checkpoint_every=500`, `latest_every=100`). Fixed `SFTConfig.prob_dist` to normalize by `max(0, sources[k] - used[k])` instead of total source counts.
- **Implemented (`v4/sft_train.py`):**
  - `build_splits`, `pack_rows`, `build_train_rows`, and `get_batch`: reads `metadata.json` offsets and `<name>.bin` / `<name>-tgt.bin` memmaps, carves `val_frac` out of each source's target count (avoiding overflow on `everyday` and `OpenThink`), shuffles per epoch, greedily packs complete conversations into 2,049-token buffers (`PAD_ID = 2`, `65535 -> -100`, shifted once to `[B, 2048]`), and computes exact packed `num_updates`, `warmup_updates`, and `cooldown_updates` before initializing `WSDScheduler`.
  - `batch_loss`, `evaluate`, and `train_update`: applies `document_boundaries` / `document_mask` on packed rows (each conversation starts with `<|endoftext|>`), weights each micro-batch loss and z-loss by `micro_tokens / batch_tokens` (supervised `!= -100` tokens), and pads short validation chunks up to `micro_batch` with `PAD_ID` / `-100` to avoid compile recompiles across sources.
  - `train`, `atomic_save`, `save_checkpoint`, and `load_checkpoint`: loads pretrained weights (supporting both weights-only `_final.pt` and checkpoints with a `"model"` key) before `model.compile(mode="max-autotune-no-cudagraphs")` when not resuming from `_latest.pt`; saves `_stable.pt`, numbered checkpoints, `_latest.pt`, and weights-only `_final.pt`; raises on non-finite gradient norm before logging or saving.
- **Verified on laptop CUDA (synthetic data + non-Triton stand-in model):** temporary `.bin` / `-tgt.bin` / `metadata.json` test passed split disjointness, target caps, packing bounds (`<= seq_len + 1`), shift/mask/padding checks, padded vs. unpadded `evaluate` agreement (`< 1e-4`), micro-batch token-weighted accumulation vs. full batch (`loss_diff = 3.81e-6`), and exact resume from update 2 against an uninterrupted 4-update run (`max_resume_diff = 0.0`). Compiled FLA `MiniK3` on the real desktop SFT data, decoded Gate 8 spot-checks, and live W&B logging remain to be run on the 3090.


## 2026-12-27 — SFT v1 completion, chat driver, generative `ifeval` harness, and cross-model comparisons

### SFT v1 training run (`mdsi92g1`)

**Measured from local W&B config/summary (`v4/wandb/run-20261226_221133-mdsi92g1/`).** Compiled D150_C (`158,678,390` params, commit `04c423d`) initialized from `runs/25B/Mini-K3_25B_s6_r030_final.pt` trained on the desktop RTX 3090 in 4 h 32 min (`16,320 s`), completing `6,102` updates (`195,269` packed train rows, `225,917,518` supervised tokens) with `seqs_per_update=32`, `micro_batch=8`, fresh `CustomMuon` (LR `0.001`, WD `0.005`) + `AdamW` (LR `0.0001`, tied-embedding WD `0.1`), `warmup=305` (5%), and `cooldown=2,136` (`cooldown_frac=0.35`). Checkpoints `500`–`6000`, `_stable.pt`, `_latest.pt`, and weights-only `Mini-K3_sft_final.pt` are in `v4/runs/sft/`.

- Final training metrics: `loss = 1.0787`, `z_loss = 0.00355`, `total_loss = 1.0822`, `grad_norm = 0.3228`.
- Final validation losses (`val_loss/mix = 1.0874`): `NuminaMath-TIR` `0.6822`, `smol-rewrite` `0.6951`, `OpenMathInstruct-1` `0.7475`, `SmallThoughts` `0.8776`, `OpenThink-hybrid` `1.0470`, `smol-smoltalk` `1.1356`, `smol-summarize` `1.1946`, `smoltalk2-everyday` `1.3751`, `smoltalk2-systemchats` `1.4361`.

### Interactive chat (`v4/chat.py`) and generative benchmark harness (`v4/tests/sft/benchmark.py`)

- Added `v4/chat.py`: matches `tokenize_sft` formatting, uses `MiniK3` cached prefill (`chunk_kda`) + single-token decode (`fused_recurrent_kda`) in BF16 autocast with UTF-8-safe streaming, `--think auto|on|off` (banning `</think>` at step 0 for `on`), `--prompt` one-shot mode, and live REPL commands (`/reset`, `/undo`, `/retry`, `/system`, `/think`, `/temp`, `/top_p`, `/top_k`, `/rep`, `/max_tokens`, `/prompt`). Eager decode ran at ~20–28 tok/s on the 3090.
- Added `v4/tests/sft/benchmark.py` and installed `langdetect` and `immutabledict` into `v4/.venv` for `ifeval`.
  - `MiniK3ChatLM` implements exact batched generation without modifying `model.py`/`layers.py`: individual `B=1` prefill per prompt (no pad contamination in `ShortConvolution`/`chunk_kda`), collated KDA + right-padded MLA caches, and batched `T=1` decode with an explicit boolean `attn_mask` masking only prefill pad slots. Verified exact string agreement (`[True, True, True, True]`) on `B=4` mixed-length prompts (`[12, 16, 25, 38]`) against `B=1`.
  - `HFChatLM` evaluates HuggingFace instruct/thinking models in the same `lm-eval` harness without `accelerate`, respects `generation_config.eos_token_id`, strips `<think>...</think>` (including prompt-prefilled `<think>\n`), and delegates to `model.fast_generate` when available (used by `KLM-1.6-Chat`).

### Base-task retention + `boolq` (v4 base vs. v4 SFT vs. old v3 `mini-k3-125m-sft`)

**Measured on the desktop RTX 3090** (`--batch-size 64`, same `lm-eval` harness). Saved to `v4/tests/sft/results_sft_base_tasks.json`, `v4/tests/sft/results_base_boolq.json`, and `v4/tests/sft/results_old_minik3_base_tasks.json`. Old v3 (`D:\python\ml\mini-k3-125m-sft`, 125.9M total / 63.3M active MoE, 2.39B pretrain tokens, 1-epoch `smol-smoltalk` SFT) was evaluated using its built-in exact zero-drop `MoE._dispatch_loop` (FP32 1-step batched vs. `B=1` logit `max_abs = 3.74e-5`).

| Task | Metric | Old v3 `mini-k3-125m-sft` | v4 Base final | v4 SFT final | v4 SFT − Base |
| --- | --- | ---: | ---: | ---: | ---: |
| `hellaswag` | `acc` / **`acc_norm`** | 28.67 / **30.01** | 33.35 / **38.75** | 33.42 / **38.21** | +0.07 / **−0.54** |
| `arc_easy` | **`acc`** / `acc_norm` | **42.76** / 39.56 | **56.94** / 50.13 | **55.60** / 50.29 | **−1.35** / +0.17 |
| `arc_challenge` | `acc` / **`acc_norm`** | 19.45 / **23.55** | 23.38 / **27.73** | 25.68 / **28.07** | +2.30 / **+0.34** |
| `sciq` | **`acc`** / `acc_norm` | **72.90** / 65.60 | **84.30** / 74.10 | **81.40** / 74.20 | **−2.90** / +0.10 |
| `piqa` | **`acc`** / `acc_norm` | **59.74** / 58.87 | **66.49** / 66.38 | **64.80** / 66.00 | **−1.69** / −0.38 |
| `lambada_openai` | `acc` / `ppl` | 19.41 / 265.13 | 35.13 / 32.66 | 32.23 / 42.13 | −2.89 / +9.47 |
| `arithmark3` | `acc` / **`acc_norm`** | 38.40 / **38.60** | 36.60 / **36.90** | 37.00 / **36.90** | +0.40 / **0.00** |
| `boolq` | `acc` | 51.25 | 62.17 | 61.99 | −0.18 |

- SFT v1 preserved base length-normalized accuracy (`acc_norm` within ~0.5 pts; `arc_challenge` raw `acc` +2.30 pts) with the expected raw-continuation shift on `lambada_openai`. `boolq` (~62.0%) sat at the majority-class (`yes`) baseline for both v4 checkpoints.
- v4 SFT led old v3 by +4.5 to +12.8 points across 7 of 8 tasks and cut LAMBADA perplexity 6× (`265 → 42`).

### Same-harness `ifeval` comparison (541 prompts, greedy, `max_gen_toks=1280`)

**Measured on the desktop RTX 3090.** Saved under `v4/tests/sft/` (`ifeval_minik3.json`, `ifeval_smollm_135m.json`, `ifeval_smollm2_135m.json`, `ifeval_klm16.json`, `ifeval_old_minik3_low.json`, `ifeval_old_minik3_medium.json`). Note: the two SmolLM runs preceded the `HFChatLM` per-row EOS counter fix, so their EOS/cap split is omitted below (decoded text and scores were unaffected).

| Model | Params (non-emb) | Pretrain / Post-train | Prompt strict | Prompt loose | Inst strict | Inst loose | EOS / Cap |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `HuggingFaceTB/SmolLM-135M-Instruct` | 135M (~106M) | 600B + SFT | 10.91% ± 1.34 | 12.38% ± 1.42 | 22.06% | 23.74% | — |
| Old v3 `mini-k3-125m-sft` (`effort=medium`) | 125.9M (63.3M active) | 2.39B + `smol-smoltalk` | 14.97% ± 1.54 | 17.01% ± 1.62 | 28.30% | 31.06% | 230 / 311 (57.5% cap) |
| **Mini-K3 v4 SFT** (`think=auto`) | **159M (138M)** | **25B raw (~10B pos) + SFT v1** | **16.64%** ± 1.60 | **18.30%** ± 1.66 | **29.14%** | **30.82%** | 304 / 237 (43.8% cap) |
| Old v3 `mini-k3-125m-sft` (`effort=low`) | 125.9M (63.3M active) | 2.39B + `smol-smoltalk` | 19.22% ± 1.70 | 21.26% ± 1.76 | 30.10% | 32.37% | 327 / 214 (39.6% cap) |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 135M (~106M) | 2T + SmolTalk SFT + DPO | 23.66% ± 1.83 | 24.77% ± 1.86 | 36.57% | 38.85% | — |
| `MinimaLabs/KLM-1.6-Chat` (`/think`) | 99M | Hybrid + 45B SFT + 6 RL | **58.96%** ± 2.12 | **62.29%** ± 2.09 | **64.87%** | **67.27%** | 406 / 135 (25.0% cap, 46 unclosed `<think>`) |

- `KLM-1.6-Chat` ran all 541 prompts in 46 s via its built-in Triton/CUDA-graph `fast_generate`; its gap below the card's 66.9% is consistent with 135 prompts (46 unclosed `<think>`) hitting the 1,280-token cap on its 4,100-token vocabulary (vs. its default 4,096 cap).

### Qualitative 40-prompt comparison and SFT v1 diagnosis

Gavin tested Mini-K3 v4 SFT interactively across 40 prompts (everyday QA, strict constraints, extraction, grammar/rewriting, emails, simple math/logic, Python, and in-context recall); the same 40 prompts were then run greedy on `SmolLM2-135M-Instruct` and `KLM-1.6-Chat` (`/no_think` and `/think`).

- **Observed SFT v1 defects (traced to `v4/prep/sft.py` and `v4/config.py`):**
  1. `OpenMathInstruct-1` (12K) leaves `<llm-code>` / `<llm-code-output>` tags in answers, causing hallucinated code outputs on trivial arithmetic (`3 - 2 = 3`, `10 - 3 = 2`, `24 - 3 = 26`). `NuminaMath-TIR` (10K) leaks `import sympy as sp` on non-math recall prompts (secret password lookup).
  2. Heavy math/reasoning share (~29% of SFT) causes simple lookup questions (`Orange = 83`, `Let A=7, B=12, C=3. What is B?`, `2023 revenue`) to be over-complicated into wrong equations. (Both `SmolLM2-135M-Instruct` and `KLM-1.6-Chat` also exhibited similar math over-complication on `B = 12` / `Orange = 83` / `2023 revenue`.)
  3. `smol-rewrite` and `smol-summarize` put instructions in the `system` prompt only; moving instructions into the system prompt immediately improved 1-sentence summarization and email rewriting, whereas user-turn requests often copied verbatim or dropped details.
  4. `<think>` triggers mainly on system prompts (`smoltalk2-systemchats`, `SmallThoughts`) or math/logic riddles (`OpenThink`), and rarely on plain user prompts.
- **Cross-model perspective:** everyday world-knowledge QA (umbrellas, fridge vs. freezer, bicycles, ice cubes, metal in microwaves) was unreliable across all three ~100–160M models (including 2T-token `SmolLM2-135M-Instruct` and 45B-SFT+RL `KLM-1.6-Chat`). Where `KLM-1.6-Chat` pulled far ahead was strict formatting/constraints, grammar correction, faithful rewriting/emails, state updates (`blue -> green`), non-cheating Python (`find_largest` without `max()`), and simple `/think` arithmetic (~8/9 vs. ~1/9 for Mini-K3 SFT and ~2/9 for SmolLM2).
- **Assessment (not yet implemented):** v4 pretraining delivered a large base-capability gain over v3, while old v3's `effort=low` (`"Answer briefly."`) still beat v4 SFT on `ifeval` (19.22% vs. 16.64%) via cleaner SFT data and shorter stops. For SFT v2, dropping `OpenMathInstruct-1` and `NuminaMath-TIR`, rebalancing/trimming verbose `smol-smoltalk` and long reasoning traces, moving half of `smol-rewrite`/`smol-summarize` instructions into user turns, and adding custom extraction, constraint, grammar, and grounded-update examples are the highest-leverage next steps.

## 2026-12-27 ? Shared SFT candidate prepared

Gavin selected eight sources and a budget of 500M?650M supervised tokens. Codex verified SHA-256 and lengths for 126 new Hugging Face files (29,616,902,002 bytes) and reused local Smol-Smoltalk and OpenThink hybrid exports. All new data and one-off scripts are gitignored under `v4/data/general_sft/`. See its README, downloads.json, sources.json and summary.json. No change to training defaults or v1 data. Training has not started.

- Selected Nemotron IF-Chat v3 instruction following and chat, ten SmolTalk2 SFT subsets, UltraData-SFT-2605 no_think IF/Knowledge/Code/Math shards, UltraChat train_sft, OpenMathInstruct-2 train_1M GSM8K and augmented GSM8K, KodCode-V1 train Prefill/Algorithm/Data_Structure/Docs instruct and complete, plus the two reused sources. Codex chose shard counts and per-source caps. Selection reads in file order to those caps. No near-duplicate, benchmark contamination or answer-quality audit.
- Used the project chat format and 32K tokenizer. Discarded overlength rows, screened CJK ranges and malformed tags, and deduplicated exact formatted chats or math/code questions. Moved the instruction into user turns for 26,580 rewrite and 47,181 summary rows, retaining the originals for the other half. Verified unchanged answers. The active files are mixed-rewrite and mixed-summarize. Original editing exports are intermediates.
- Re-encoded all 1,611,156 chats and verified every saved token, leading EOT, assistant spans, masks and offsets. 2,336,408 direct assistant turns use empty think blocks and 46,198 contain thoughts. Nemotron Chat skips missing user prompts and supervises only the last assistant turn. Two tool-call markers appeared in masked prior turns. The existing v1 tokenizer would lose that masking.
- Measured 636,801,797 supervised tokens before splitting. The trainer's seed 0, 1% validation split (16,112 chats), one epoch and 32 sequences per update yield 630,408,826 supervised training tokens in 18,852 full updates, excluding nine leftover rows. These are packing results only.

## 2026-12-28 — Missing reasoning traces in shared SFT

Nemotron IF-Chat v3 and UltraData-SFT contributed no reasoning traces. The converter dropped Nemotron's separate `reasoning_content` field from both IF and Chat. UltraData's `no_think` subsets were selected, excluding its thinking variants. Both datasets retained the final answers with empty `<think>` blocks.
