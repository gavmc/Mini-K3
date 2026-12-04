# Mini-K3

**Small language models built and trained from scratch on a single RTX 3090.**

Mini-K3 is an independent PyTorch research project exploring Kimi-inspired architectures on consumer hardware. V4 combines Kimi Delta Attention (KDA), gated multi-head latent attention (MLA), and dense SwiGLU FFNs. MoE and attention residuals are later experiments.

The practical question is which ideas improve a useful small model under a limited training budget. The target behaviors are instruction following, rewriting, short summarization, copying names and numbers, following list constraints, and clean stopping.

> **Status (December 2026).** Gavin selected D150_C, a 158.7M-parameter dense hybrid, after four 100M-token pilots. In the matched comparison it processed 34,282 training tokens/s on one RTX 3090. The 20B-token run is planned. V4 currently has pilot weights and per-source validation losses. Generation and instruction tuning are future work.

This is an educational research project and an independent implementation, with no affiliation with Moonshot AI.

## Goals and scope

- Train a useful small language model on one RTX 3090 with 24 GB VRAM.
- Use a context length of 2,048 tokens.
- Target approximately 20B pretraining tokens for the selected model; smaller pilots are additional unless explicitly budgeted otherwise.
- Compare width and depth using measured throughput, memory, and learning results.
- Establish a dense FFN baseline before experimenting with MoE or AttnRes.
- Use FLA for training and keep custom Triton kernels as educational references.

D150_C is the selected configuration. The main-run training recipe is still open.

## Versions

| Version | Purpose | Contents |
| --- | --- | --- |
| [`v1/`](v1/) | Early MoE experiments | Expert training and merging code |
| [`v2/`](v2/) | Earlier end-to-end iteration | Model, data preparation, pretraining, SFT, sampling, optimizers, and design notes |
| [`v3/`](v3/) | FLA-based architecture prototype | Hybrid KDA/MLA model, latent MoE, AttnRes, configuration, and synthetic benchmark |
| [`v4/`](v4/) | Current development | Dense KDA/MLA model, optimizers, scheduler, pilot training and validation, throughput benchmarks, tokenizer, and sample preparation |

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

MLA compresses each token to a shared normalized latent, reconstructs per-head keys and values, and applies causal scaled-dot-product attention followed by a sigmoid output gate. It uses no explicit positional encoding; positional information reaches it through the preceding KDA layers.

The cache stores latents. Keys and values for the full history are reconstructed on each call. Multi-token cache extensions use an offset causal mask.

### Model interface

```python
loss = model(input_ids, targets=targets)
logits, cache = model(input_ids, cache=cache, use_cache=True)
```

With targets, the model returns a scalar fused linear cross-entropy loss with `ignore_index=-100`. Callers shift targets once: `input_ids = tokens[:, :-1]`, `targets = tokens[:, 1:]`.

Caches are passed explicitly and are not stored on the model. FLA convolution caches may be mutated in place, so clone a cache before branching from a shared prefix. Causal behavior and full-sequence versus cached-decoding agreement still need recorded correctness checks.

## Measured 100M-token pilots

Three matched runs used the same sampled windows, seed, and fixed validation split on the desktop RTX 3090. Each ran 1,220 updates of 40 sequences at context 2,048. Validation loss is in nats per token, weighted by the intended 70/15/15 source mix. Training throughput excludes evaluation intervals. Elapsed time includes evaluation.

| Model | Parameters | Micro-batch | Validation loss | Training tokens/s | Elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| **D150_C** | **158,661,750** | **10** | **3.3532** | **34,282** | **52m 53s** |
| D150_B | 152,893,890 | 10 | 3.3705 | 33,086 | 57m 47s |
| D300_C | 298,734,066 | 5 | 3.2923 | 20,151 | 1h 29m 40s |

D300_C reached the lowest loss at equal tokens. Gavin chose D150_C for its shorter training time on one GPU. At the measured rates, 20B tokens projects to 6.75 training-only days for D150_C and 11.5 for D300_C. D150_C uses width 640, 20 mixer+FFN pairs, ten heads and FFN width 2,560. An earlier D150_C pilot with different settings reached 3.3456. [Pilot records](PROJECT_LOG.md) | [Candidate configurations](v4/tests/model_configs.json)

## Optimizers and scheduler

[`init_optim`](v4/optimization/optim.py) returns batched `CustomMuon` and PyTorch AdamW. Muon receives most matrices; AdamW receives the tied embedding, convolution weights, and vectors. RMSNorm gains and tagged decay parameters have zero weight decay.

Current provisional defaults are Muon LR 0.01, momentum 0.95, weight decay 0.1; AdamW LR 0.001, betas (0.9, 0.95), weight decay 0; global gradient clipping at 1.0. These settings have not been tuned in learning pilots.

[`WSDScheduler`](v4/optimization/scheduler.py) implements linear warmup, a constant phase, and `1 - sqrt(progress)` cooldown to zero. Phase lengths count optimizer updates. Each optimizer needs its own scheduler with the corresponding `base_lr`. The matched pilots used 100 warmup updates and 244 cooldown updates.

## Tokenizer and pretraining sample

[`v4/tokenizer/tokenizer-32K.json`](v4/tokenizer/tokenizer-32K.json) is a byte-level BPE tokenizer trained on the downloaded sample. It uses individual-digit splitting, `add_prefix_space=False`, and a full byte alphabet. It has passed exact round-trip checks and has a maximum token ID of 31,999. It has not been formally declared final.

Special tokens in ID order are `<|im_start|>`, `<|im_end|>`, `<|pad|>`, `<|endoftext|>`, `<think>`, and `</think>`.

The intended pretraining mix by tokens is **70% FineWeb-Edu (`sample-10BT`), 15% Cosmopedia-v2, and 15% Stack-Edu (Python)**. Download budgets use upstream token counts or a character estimate, so the stored sample has different proportions under this tokenizer:

| Source | Documents | Actual tokens, including EOT | Share |
| --- | ---: | ---: | ---: |
| FineWeb-Edu | 84,377 | 91,265,189 | 72.129% |
| Cosmopedia-v2 | 23,319 | 17,262,193 | 13.643% |
| Stack-Edu Python | 21,524 | 18,003,105 | 14.228% |
| **Total** | **129,220** | **126,530,487** | **100%** |

The sample was downloaded with a 125M proxy-token budget. The `sample-100M` directory name is approximate. The pilot picks a source independently for each training sequence with 70/15/15 probabilities.

Tokenization processes each source separately in batches of up to 1,000 documents, appends one `<|endoftext|>` (ID 3) per document, and writes a flat binary stream with dtype `<u2` (little-endian uint16). No padding or truncation is configured. The three `.bin` files occupy 253,060,974 bytes, approximately 253 MB. `metadata.json` records token counts, the tokenizer path, and the EOT string.

On 2026-11-13, every saved token was compared against re-tokenizing every source document plus its EOT. All three streams matched exactly, file sizes matched metadata, all IDs were valid, and EOT counts matched document counts. First, middle, and last documents per source also decoded exactly to the original text, including Python whitespace.

At load time the pilot reserves 240 fixed validation windows per source at its tail, with the split immediately after an EOT. Training windows are sampled with replacement before the split. Attention and recurrent state can cross EOT boundaries inside a window.

## Getting started

Development uses native Windows on an RTX 3090, Ryzen 5 5600X, and 64 GB RAM. [`v4/requirements.txt`](v4/requirements.txt) declares dependency pins, including PyTorch, `triton-windows` on Windows, FLA, Pydantic, Tokenizers, and Datasets. Install CUDA-enabled PyTorch and the platform-appropriate Triton first, then the remaining requirements. The pins describe the declared environment; compatibility still depends on the installed CUDA and platform setup.

Run V4 commands from inside `v4/` so local imports resolve:

```bash
git clone https://github.com/gavmc/Mini-K3.git
cd Mini-K3/v4
```

### Download the sample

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

### Run a V4 training pilot

After preparing all three token streams, check the overrides in the pilot entry point. It currently selects `D300_C` with micro-batch 5. To reproduce the selected D150_C configuration, set `train_cfg.model = "D150_C"` and `train_cfg.micro_batch = 10`. Create the checkpoint directory on a fresh checkout. [Pilot script](v4/tests/runs/sample_train.py)

```bash
python -c "from pathlib import Path; Path('tests/models').mkdir(parents=True, exist_ok=True)"
python -m tests.runs.sample_train
```

With logging enabled, the script evaluates each source and logs to the W&B project `Mini-k3`. It saves final weights to `tests/models/<model>_<budget>.pt`, overwriting an existing file of the same name. Full training-state checkpoints and resume are still pending.

### Run the V4 synthetic benchmark

```bash
python -m tests.throughput.throughput
```

Edit `runs` and `batch_sizes` at the top of [`throughput.py`](v4/tests/throughput/throughput.py). Run one model and one batch size per process: multiple configurations in one process previously hit the compiler recompile limit and fell back to eager execution. Results append to `v4/tests/throughput/throughput.md`.

The benchmark includes BF16 autocast, backward, gradient clipping, both optimizers, and both schedulers. It is a synthetic performance probe.

## Custom KDA kernels

[`v4/kernels/`](v4/kernels/) contains educational PyTorch and Triton recurrent and chunkwise implementations and backward comparisons. These files currently import `dtypes`, `torch_map`, and `tl_map`, which no longer exist in `config.py`, so the kernel scripts do not run as-is. Model training uses FLA.

## Earlier checkpoint

An earlier model is available at [gav6/mini-k3-125m-sft](https://huggingface.co/gav6/mini-k3-125m-sft). It uses its own generation code rather than the standard Transformers loading interface.

That checkpoint is a research artifact. Instruction following, factual accuracy, repetition, and longer responses remain areas for improvement. It is the released instruction-tuned checkpoint. V4 has completed short pretraining pilots.

## Before the main run

- Verify causality, cache agreement, tied-weight loss and gradients, and compiled/eager agreement. Implement and test full checkpoint/resume.
- Measure seed variation, tune learning rates and weight decay, and build a generation evaluation for copying, rewriting, constraints, and stopping.

Two training experiments are under consideration. Early **token-superposition training** would group adjacent tokens into bags, then return to ordinary next-token training. The pilot would measure standard validation loss after recovery, wall time, raw tokens consumed and exact copying. A separate **grounded-data cooldown** would mix source documents and fact-preserving continuations into late pretraining, then compare both branches after identical instruction tuning. Olmicro provides base checkpoints for comparison, while KLM-1.6-Chat is a potential reference for instruction-following behavior. [TST paper](https://arxiv.org/pdf/2605.06546) | [Olmicro base](https://huggingface.co/allenai/olmicro-275m-base) | [KLM-1.6-Chat](https://huggingface.co/MinimaLabs/KLM-1.6-Chat)

## References

See [`v4/sources.md`](v4/sources.md) for architecture papers, implementation references, training research, dataset cards, and tokenizer/storage documentation.

Built by [Gavin McLaughlan](https://github.com/gavmc).
