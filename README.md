# Mini-K3

**Small language models built and trained from scratch on a single RTX 3090.**

Mini-K3 is an independent PyTorch research project exploring Kimi-inspired architectures on consumer hardware. V4 combines Kimi Delta Attention (KDA), gated multi-head latent attention (MLA), and dense SwiGLU FFNs. MoE and attention residuals are later experiments.

The practical question is which ideas improve a useful small model under a limited training budget. The target behaviors are instruction following, rewriting, short summarization, copying names and numbers, following list constraints, and clean stopping.

> **December 21, 2026 · D150_C completed pretraining.** The 158,678,390-parameter model read 25B raw token IDs in 82 h 43 min on one RTX 3090. Its final weighted next-token validation loss was **2.3803 nats/token (0.7827 bits per byte)**.

[Training results](#training-results) · [Getting started](#getting-started) · [Training and resume](#training-and-resume) · [Project log](PROJECT_LOG.md)

This is an educational research project and an independent implementation, with no affiliation with Moonshot AI.

## Training results

### D150_C · 25B raw tokens

Run 2 processed **9,995,059,200 model positions** in 40,670 updates. The first 12,201 updates used token-superposition training (TST) with six tokens per bag. The remaining 28,469 used ordinary next-token prediction. The final evaluation was the best of 83 on every source.

| Validation source | Token weight | Loss (nats/token) | Bits per byte ↓ |
| --- | ---: | ---: | ---: |
| FineWeb-Edu | 70% | 2.7550 | 0.8862 |
| Cosmopedia-v2 | 15% | 1.7705 | 0.4976 |
| Stack-Edu Python | 15% | 1.2413 | 0.5620 |
| **Weighted mix** | **100%** | **2.3803** | **0.7827** |

Bits per byte (BPB) divides prediction loss in bits by the number of text bytes in the scored targets. The mix applies the 70/15/15 weights to both totals before division. EOT predictions contribute loss and zero text bytes.

Validation uses 240 fixed, document-masked windows per source, excludes z-loss and measures ordinary next-token prediction throughout. The mix fell from 6.4172 at update 12,000 to 2.8804 after just 299 ordinary updates. It reached 2.5383 just before cooldown and 2.3803 at completion, equivalent to a weighted perplexity of 10.81.

### Final base-model benchmarks

The [evaluation script](v4/tests/pretrain/benchmark.py) uses `lm-eval` to score continuations. The [final results](v4/tests/pretrain/results_final.json) cover 22,581 examples. Length-normalized accuracy uses the harness’s `acc_norm` metric where available.

| Task | Examples | Accuracy | Length-normalized accuracy |
| --- | ---: | ---: | ---: |
| HellaSwag | 10,042 | 33.35% | 38.75% |
| ARC-Easy | 2,376 | 56.94% | 50.13% |
| ARC-Challenge | 1,172 | 23.38% | 27.73% |
| SciQ | 1,000 | 84.30% | 74.10% |
| PIQA | 1,838 | 66.49% | 66.38% |
| LAMBADA (OpenAI) | 5,153 | 35.13% | — |
| Arithmark-3.0 | 1,000 | 36.60% | 36.90% |

LAMBADA last-word perplexity was **32.66**. From [15k updates](v4/tests/pretrain/results_15k.json) to the final checkpoint, LAMBADA accuracy rose from 27.03% to 35.13% and normalized HellaSwag accuracy rose from 33.21% to 38.75%.

These scores measure the pretrained model. Instruction following and open-ended generation still need separate evaluation. See the [project log](PROJECT_LOG.md) for scoring details, timings and diagnostics.

### What changed after run 1?

The first run stopped after 11,343 updates. Between 10k and 11k, loss on the same 120 held-out six-token sequences rose from 5.5019 to 5.6234. Every sequence got worse. Run 2 added MLA query/key RMSNorm, MLA output and FFN down-projection biases, document masking, z-loss and tied embedding decay. Training loss stayed near 5.34 through the earlier trouble spot. The changes were tested together, so the cause of the first regression remains open.

### Earlier comparison at equal model positions

Both pilots ran 4,880 updates of 40 × 2,048 positions. Token-superposition training (TST) let the model read more raw tokens in about the same time. Ordinary training finished with slightly lower next-token validation loss.

| Training method | Raw tokens read | Time | Final validation loss |
| --- | ---: | ---: | ---: |
| Ordinary | 400M | 3.38 h | **2.9415** |
| TST followed by ordinary | 1B | 3.39 h | 2.9697 |

Both used Muon decay 0.1. These runs and the [100M pilots](#measured-100m-token-pilots) predate document masking. The current validation windows provide less cross-document context, so changes in loss across versions need care. See the [project log](PROJECT_LOG.md) for the decay sweep and checkpoint diagnostics.

## Versions

| Version | Purpose | Contents |
| --- | --- | --- |
| [`v1/`](v1/) | Early MoE experiments | Expert training and merging code |
| [`v2/`](v2/) | Earlier end-to-end iteration | Model, data preparation, pretraining, SFT, sampling, optimizers, and design notes |
| [`v3/`](v3/) | FLA-based architecture prototype | Hybrid KDA/MLA model, latent MoE, AttnRes, configuration, and synthetic benchmark |
| [`v4/`](v4/) | Current development | Dense KDA/MLA model, optimizers, scheduler, TST and ordinary training, validation, checkpoints, tokenizer, and benchmarks |

These versions are separate experiments. Their configurations, checkpoints, and entry points are not interchangeable.

## V4 architecture

The model lives in [`v4/model/model.py`](v4/model/model.py), with layers in [`v4/model/layers.py`](v4/model/layers.py).

Each block contains three KDA mixers followed by one MLA mixer. Every mixer has a dense SwiGLU FFN after it. Each mixer and FFN has its own pre-RMSNorm and additive residual. `cfg.layers` counts mixer+FFN pairs, so the model builds `layers // 4` blocks. A final RMSNorm precedes the output, and the 32,000-token embedding and output projection share weights.

### Kimi Delta Attention

- Separate Q/K/V projections followed by short causal convolutions with kernel size 4.
- Per-head update strengths and per-key-channel decay gates computed in FP32.
- Query/key L2 normalization inside the FLA kernel.
- Per-head output RMSNorm and a learned sigmoid output gate.
- Explicit recurrent-state and convolution-state caches.

The training and prefill path uses [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) `chunk_kda`. Single-token evaluation with gradients disabled uses `fused_recurrent_kda`.

### Gated latent attention

MLA compresses each token to a shared normalized latent, reconstructs per-head keys and values, and RMS-normalizes queries and keys per head. Causal scaled-dot-product attention feeds a sigmoid-gated output projection. MLA uses no explicit positional encoding. Position information reaches it through the preceding KDA layers.

The cache stores latents. Keys and values for the full history are reconstructed on each call. Multi-token cache extensions use an offset causal mask.

### Document boundaries and TST

The trainer reads sequential, non-overlapping rows from each source. Each row starts a new segment. An end-of-text token (EOT, ID 3) starts another segment **as an input**. This lets the preceding token predict EOT and prevents the next document from attending to earlier text.

[Boundary helpers](v4/util.py) produce packed offsets for KDA recurrence and all three short convolutions. MLA layers share one causal mask that permits attention only within the same document.

During [TST](https://arxiv.org/pdf/2605.06546), the model averages the embeddings of six consecutive tokens and predicts the next bag. A bag that crosses a boundary has two roles.

| Bag | Tokens used |
| --- | --- |
| Raw tokens | `A B EOT C D E` |
| Target predicted by the previous position | `A B EOT` |
| Input for predicting the next bag | `EOT C D E` |

Each position contributes equally to the loss. If a bag contains several EOTs, the target ends at the first and the input starts at the last. Tokens between those boundaries are skipped.

### Model interface

```python
import torch
from train import batch_loss

# Use [B, T + 1] CUDA token IDs, or [B, T + 1, 6] bags with tst=True.
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss, z_loss = batch_loss(model, tokens, tst=False)
prediction_loss = loss.detach() - z_loss
loss.backward()
```

`batch_loss` shifts once and supplies both masks. Calling `model(input_ids, targets=targets)` directly expects already shifted targets and omits document isolation by default. Both paths return the total loss and the separately reported z-loss. Ordinary targets support `ignore_index=-100`.

Without targets, `logits, cache = model(input_ids, cache=None, use_cache=True)` starts a cached sequence. Packed document masks cannot be combined with the decoding cache.

Caches are passed explicitly and are not stored on the model. FLA convolution caches may be mutated in place, so clone a cache before branching from a shared prefix. Causal behavior and full-sequence versus cached-decoding agreement still need recorded correctness checks.

## Measured 100M-token pilots

Three matched runs used the same sampled windows, seed, and fixed validation split on the desktop RTX 3090. Each ran 1,220 updates of 40 sequences at context 2,048. Validation loss is in nats per token, weighted by the 70/15/15 source mix. Training throughput excludes evaluation intervals. Elapsed time includes evaluation. Parameter counts describe the November models, before the new norm gains and biases.

| Model | Parameters | Micro-batch | Validation loss | Training tokens/s | Elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| **D150_C** | **158,661,750** | **10** | **3.3532** | **34,282** | **52m 53s** |
| D150_B | 152,893,890 | 10 | 3.3705 | 33,086 | 57m 47s |
| D300_C | 298,734,066 | 5 | 3.2923 | 20,151 | 1h 29m 40s |

D300_C reached the lowest loss at equal tokens. Gavin chose D150_C for its shorter training time on one GPU. At the measured rates, 20B tokens projects to 6.75 training-only days for D150_C and 11.5 for D300_C. D150_C uses width 640, 20 mixer+FFN pairs, ten heads and FFN width 2,560. An earlier D150_C pilot with different settings reached 3.3456. [Pilot records](PROJECT_LOG.md) | [Candidate configurations](v4/tests/model_configs.json)

## Optimizers and scheduler

The current [configuration](v4/config.py) uses two optimizers from [`init_optim`](v4/optimization/optim.py).

| Optimizer | Parameters | Peak LR | Weight decay |
| --- | --- | ---: | ---: |
| Batched CustomMuon | Most matrices | 0.01 | 0.005 (provisional) |
| AdamW | Tied embedding and output | 0.001 | 0.1 |
| AdamW | Convolution weights, biases and other vectors | 0.001 | 0 |

Muon momentum is 0.95 and AdamW betas are (0.9, 0.95). Global gradient clipping uses a limit of 1.0. The [fused loss](v4/kernels/fused_ce.py) adds `1e-4 * mean(logsumexp(logits) ** 2)` once per prediction position.

Each optimizer has a [WSD scheduler](v4/optimization/scheduler.py) spanning both training phases. The default run warms up for 1,000 updates, holds the peak LR, then cools down over the final 8,134 updates using `1 - sqrt(progress)`.

## Tokenizer and pretraining sample

[`v4/tokenizer/tokenizer-32K.json`](v4/tokenizer/tokenizer-32K.json) is a byte-level BPE tokenizer trained on the downloaded sample. It uses individual-digit splitting, `add_prefix_space=False`, and a full byte alphabet. It has passed exact round-trip checks and has a maximum token ID of 31,999. It has not been formally declared final.

Special tokens in ID order are `<|im_start|>`, `<|im_end|>`, `<|pad|>`, `<|endoftext|>`, `<think>`, and `</think>`.

The 25B dataset contains **25,008,241,852 IDs across 25,708,032 documents**. Each update takes 84 FineWeb-Edu, 18 Cosmopedia-v2 and 18 Stack-Edu Python rows. This gives a 70/15/15 mix. The full preparation used FineWeb-Edu `sample-100BT`.

The smaller **100M sample** below uses `sample-10BT`. Download budgets use upstream counts or a character estimate, so the stored proportions differ slightly.

| Source | Documents | Actual tokens, including EOT | Share |
| --- | ---: | ---: | ---: |
| FineWeb-Edu | 84,377 | 91,265,189 | 72.129% |
| Cosmopedia-v2 | 23,319 | 17,262,193 | 13.643% |
| Stack-Edu Python | 21,524 | 18,003,105 | 14.228% |
| **Total** | **129,220** | **126,530,487** | **100%** |

The sample was downloaded with a 125M proxy-token budget. The `sample-100M` directory name is approximate.

Tokenization processes each source separately in batches of up to 1,000 documents, appends one `<|endoftext|>` (ID 3) per document, and writes a flat binary stream with dtype `<u2` (little-endian uint16). No padding or truncation is configured. The three `.bin` files occupy 253,060,974 bytes, approximately 253 MB. `metadata.json` records token counts, the tokenizer path, and the EOT string.

On 2026-11-13, every saved token was compared against re-tokenizing every source document plus its EOT. All three streams matched exactly, file sizes matched metadata, all IDs were valid, and EOT counts matched document counts. First, middle, and last documents per source also decoded exactly to the original text, including Python whitespace.

The current trainer reserves 240 fixed ordinary validation windows of 2,049 IDs per source after an EOT cut. It checks that the remaining training data can cover the configured schedule.

## Getting started

Development uses native Windows on an RTX 3090, Ryzen 5 5600X, and 64 GB RAM. [`v4/requirements.txt`](v4/requirements.txt) declares dependency pins, including PyTorch, `triton-windows` on Windows, FLA, Pydantic, Tokenizers, and Datasets. Install CUDA-enabled PyTorch and the platform-appropriate Triton first, then the remaining requirements. The pins describe the declared environment; compatibility still depends on the installed CUDA and platform setup.

Run V4 commands from inside `v4/` so local imports resolve:

```bash
git clone https://github.com/gavmc/Mini-K3.git
cd Mini-K3/v4
```

### Download the sample

This optional example prepares the smaller dataset. You can [test document masking](#check-document-masking-on-cuda) without downloading any data.

```bash
python -m prep.download --total-tokens 125000000 --out-dir data/sample-100M
```

The downloader writes one parquet per source. Stack-Edu content is fetched from S3 using AWS credentials loaded from `v4/.env`; keep credentials private. Use `--sources` to select individual sources and `--help` for available options.

### Tokenize the sample

Create the output directory, then run the script's configured entry point:

```bash
python -c "from pathlib import Path; Path('data/tokenized/sample-100M').mkdir(parents=True, exist_ok=True)"
python -m tokenizer.tokenizer
```

This uses the existing 32K tokenizer and writes `fineweb-edu.bin`, `cosmopedia-v2.bin`, `stack-edu-Python.bin`, and `metadata.json` under `data/tokenized/sample-100M/`. Existing output files are overwritten. Raw data and tokenized datasets are excluded from git.

Read a binary stream without loading the whole file into RAM:

```python
import numpy as np

tokens = np.memmap(
    "data/tokenized/sample-100M/fineweb-edu.bin",
    dtype="<u2",
    mode="r",
)
```

The files have no header; supply the dtype when reading. Convert training batches to `torch.long` before passing them to the model.

### Check document masking on CUDA

```bash
python -m tests.document_mask_test
```

This [test](v4/tests/document_mask_test.py) uses a small model and synthetic inputs. It needs no dataset or W&B login. It checks forward and gradient isolation, loss agreement on rows without EOT, and the TST correction against explicit token losses with activation checkpointing on and off.

## Training and resume

**The default command starts or resumes a full 25B run.** Use a fresh run name or save directory for an independent run. The sample above is too small for these settings. The large dataset and its one-off preparation scripts are local. To use the defaults, supply the same three headerless `.bin` streams under `v4/data/tokenized/sample-25B/`. For a smaller run, adjust the data directory, budget, warmup, evaluation interval and run name in [`TrainConfig`](v4/config.py). The older `tests/runs/sample_train.py` expects the previous scalar loss interface.

From `v4/`, with the project environment active and W&B configured for the default logging path, run the [trainer](v4/train.py).

```bash
python -m train
```

| Default schedule | Updates | Tokens per input position |
| --- | ---: | ---: |
| TST | 12,201 | 6 |
| Ordinary | 28,469 | 1 |

Each update accumulates 12 micro-batches of 10 rows × 2,048 positions. The full schedule processes about 10B model positions and reads 24,999,849,000 raw IDs including the extra target token or bag per row. W&B logs prediction loss, z-loss, total loss, pre-clip gradient norm, learning rates and raw IDs read. Validation measures ordinary next-token loss every 500 updates, including during TST.

- **Resume** by rerunning the command with the same configuration. The trainer automatically loads `runs/25B/<model_name>_latest.pt` if present. It restores the model, optimizers, schedulers, data offsets, PyTorch RNG states and W&B run ID.
- **Start fresh** with a unique `model_name` or a separate `save_path`. The trainer refreshes the rolling checkpoint every 500 updates, at milestones and at completion. It writes numbered checkpoints every 5,000 updates, plus `_tst.pt` at the switch and `_stable.pt` before cooldown. The final `_final.pt` contains weights only.
- **Inspect a numbered checkpoint** while training. On Windows, opening the rolling file can block its replacement and stop training.

Early compiled micro-batches ran out of memory on the 3090 during testing. The trainer collects Python garbage between micro-batches on the first update after startup, resume and the phase switch. Run 2 completed with this workaround. Full-scale resume still needs verification.

## V4 synthetic benchmark

```bash
python -m tests.throughput.throughput
```

Edit `runs` and `batch_sizes` at the top of [`throughput.py`](v4/tests/throughput/throughput.py). Run one model and one batch size per process: multiple configurations in one process previously hit the compiler recompile limit and fell back to eager execution. Results append to `v4/tests/throughput/throughput.md`.

The benchmark includes BF16 autocast, backward, gradient clipping, both optimizers, and both schedulers. It is a synthetic performance probe.

## Custom KDA kernels

The educational KDA implementations in [`v4/kernels/`](v4/kernels/) still reference removed configuration names. Training uses FLA for KDA and the local [fused cross-entropy implementation](v4/kernels/fused_ce.py) for the loss.

## Earlier checkpoint

The released [gav6/mini-k3-125m-sft](https://huggingface.co/gav6/mini-k3-125m-sft) checkpoint belongs to an earlier version and uses its own generation code. V4 has no released instruction-tuned checkpoint.

## References

See [`v4/sources.md`](v4/sources.md) for architecture papers, implementation references, training research, dataset cards, and tokenizer/storage documentation.

Built by [Gavin McLaughlan](https://github.com/gavmc).
