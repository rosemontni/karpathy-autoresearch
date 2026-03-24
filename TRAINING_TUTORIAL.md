# Training Tutorial

This guide walks through `autoresearch` from a user's point of view, starting from an empty local checkout and ending with a real training run.

The goal is to answer a simple question:

"If I have this repo on my machine, what exactly do I do, what will happen, and what should I look for?"

## What This Repo Actually Does

`autoresearch` is a tiny language-model training sandbox designed for autonomous iteration.

You do not start with a giant production training stack. You start with a small, single-GPU setup that can:

- download a dataset
- train a tokenizer
- build a GPT-style model
- train for a fixed wall-clock budget
- evaluate one comparable metric: `val_bpb`

The idea is that an agent can edit `train.py`, run a short experiment, observe the result, and repeat.

From a user point of view, there are only three important files:

- `prepare.py`: downloads data and builds the tokenizer
- `train.py`: defines the model and runs training
- `program.md`: tells your coding agent how to behave as a researcher

## The Mental Model

Here is the lifecycle in plain English:

1. You install dependencies.
2. You run `prepare.py` once.
3. `prepare.py` downloads the dataset and creates tokenizer files in a cache directory.
4. You run `train.py`.
5. `train.py` loads the tokenizer, builds the model, chooses a batch size your GPU can handle, trains for a fixed time budget, and prints a final score.
6. Once that works, you let an agent start modifying `train.py` to search for better results.

## Before You Start

For this Windows-compatible version, the intended path is:

- Windows 11
- one NVIDIA GPU
- Python managed by `uv`
- CUDA-capable PyTorch

This repo was validated locally with the following real setup:

- OS: Windows 11
- GPU: NVIDIA GeForce RTX 4070 SUPER
- VRAM: 12 GB
- Driver CUDA version: 12.8

## Step 1: Open a Terminal in the Repo

From the repo root:

```powershell
cd C:\Users\xliup\OneDrive\Documents\codex\autoresearch
```

If you are already in the folder, great. Everything below assumes commands are run from the repo root.

## Step 2: Install Dependencies

This repo uses `uv`.

If you do not already have it:

```powershell
python -m pip install uv
```

Then install the project dependencies:

```powershell
uv sync
```

What this does:

- creates `.venv`
- installs PyTorch with CUDA support
- installs tokenizer/data packages like `tiktoken`, `rustbpe`, `pyarrow`, and `requests`

On this machine, `uv sync` installed `torch==2.9.1+cu128`.

## Step 3: Prepare the Dataset and Tokenizer

Run:

```powershell
uv run prepare.py
```

What `prepare.py` does:

- selects the default dataset profile, currently `tinystories`
- downloads the parquet dataset file
- trains a BPE tokenizer
- writes tokenizer assets to the local cache
- records the active dataset for future runs

On this machine, the output looked like this:

```text
Cache directory: C:\Users\xliup\AppData\Local\autoresearch
Dataset: tinystories

Data: downloading tinystories_gpt4_clean.parquet...
Data: downloaded tinystories_gpt4_clean.parquet to C:\Users\xliup\AppData\Local\autoresearch\datasets\tinystories\data\tinystories_gpt4_clean.parquet

Tokenizer: training BPE tokenizer (tinystories)...
Tokenizer: trained in 29.5s, saved to C:\Users\xliup\AppData\Local\autoresearch\datasets\tinystories\tokenizer\tokenizer.pkl
Tokenizer: building token_bytes lookup...
Tokenizer: saved token_bytes to C:\Users\xliup\AppData\Local\autoresearch\datasets\tinystories\tokenizer\token_bytes.pt
Tokenizer: sanity check passed (vocab_size=8192)

Done! Ready to train. Active dataset is now 'tinystories'.
```

What to take away from that:

- your dataset is now cached locally
- your tokenizer is ready
- future training runs do not need to retrain the tokenizer unless you clear the cache

## Step 4: Run a Smoke Test First

Before spending five minutes on a real run, do a short validation run:

```powershell
uv run train.py --smoke-test
```

This is the fastest way to answer:

- can PyTorch see my GPU?
- can the model build?
- can a training step complete?
- can evaluation complete?

## Step 5: Understand What `train.py` Does

When you run `train.py`, the script does a few things in order.

### 1. Detects your runtime

It checks:

- GPU name
- VRAM
- compute capability
- whether BF16 and TF32 are usable

### 2. Chooses a runtime path

In this Windows-friendly version:

- attention uses PyTorch SDPA
- `torch.compile` is disabled
- activation checkpointing may be enabled
- batch size may be autotuned for your GPU

### 3. Loads the tokenizer and dataset info

It reads the tokenizer created by `prepare.py` and uses the active dataset.

### 4. Builds the GPT model

The model shape is determined by constants near the hyperparameter section in `train.py`, such as:

- `DEPTH`
- `ASPECT_RATIO`
- `HEAD_DIM`
- `TOTAL_BATCH_SIZE`

### 5. Autotunes a safe training configuration

The script tries candidate batch sizes and keeps the best one that fits into VRAM.

### 6. Trains

It trains in a loop and logs:

- step number
- smoothed loss
- learning-rate multiplier
- milliseconds per step
- tokens per second
- approximate MFU
- epoch count
- remaining time

### 7. Evaluates

At the end, it computes `val_bpb`.

This is the key score for comparing experiments. Lower is better.

## Step 6: A Real Smoke-Test Example

Here is a real `uv run train.py --smoke-test` run from this machine:

```text
torch.compile disabled in this fork runtime path.
Using PyTorch SDPA attention backend.
GPU: NVIDIA GeForce RTX 4070 SUPER
GPU VRAM: 12.0 GB
GPU CC: 8.9
GPU profile: ada-10-15gb
Consumer matrix support: yes
TF32: enabled
AMP dtype: torch.bfloat16
Vocab size: 8,192
Dataset: tinystories
Muon compute dtype: torch.bfloat16 (matching AMP dtype)
Running consumer GPU autotune in eager mode...
Autotune probe: train_batch_size=16, checkpointing=on
  accepted: tok/sec=61,085, peak_vram_mb=5401.7
Autotune probe: train_batch_size=8, checkpointing=on
  accepted: tok/sec=62,826, peak_vram_mb=2985.3
Autotune probe: train_batch_size=4, checkpointing=on
  accepted: tok/sec=61,947, peak_vram_mb=1777.1
Autotune selected candidate: batch_size=8, checkpointing=on.
```

That block tells a user several important things:

- the GPU was detected correctly
- BF16 training is available
- the repo chose SDPA instead of the original H100-specific path
- autotuning tested several training batch sizes
- `batch_size=8` was the best tradeoff on this RTX 4070 SUPER

Then training began:

```text
Trying train candidate: batch_size=8, activation_checkpointing=enabled
Model config: {'sequence_len': 2048, 'vocab_size': 8192, 'n_layer': 8, 'n_head': 4, 'n_kv_head': 4, 'n_embd': 512, 'window_pattern': 'SSSL', 'attention_backend': 'sdpa', 'use_activation_checkpointing': True, 'compute_dtype': torch.bfloat16}
```

That tells you the concrete model used for the run:

- context length: 2048
- vocab size: 8192
- layers: 8
- embedding dimension: 512
- attention heads: 4

Then the smoke-test training loop produced short progress lines:

```text
step 00000 (0.0%) | loss: 9.010334 | lrm: 1.00 | dt: 8388ms | tok/sec: 62,506 | mfu: 10.5% | epoch: 1 | remaining: 10s
step 00001 (0.0%) | loss: 9.400230 | lrm: 1.00 | dt: 8392ms | tok/sec: 62,478 | mfu: 10.5% | epoch: 1 | remaining: 10s
step 00002 (0.0%) | loss: 9.272111 | lrm: 1.00 | dt: 8380ms | tok/sec: 62,565 | mfu: 10.5% | epoch: 1 | remaining: 10s
```

Finally, evaluation completed:

```text
---
val_bpb:          2.645305
training_seconds: 0.0
total_seconds:    25.6
peak_vram_mb:     2985.3
mfu_percent:      n/a
total_tokens_M:   1.6
num_steps:        3
num_params_M:     50.3
depth:            8
dataset:          tinystories
train_batch_size: 8
eval_batch_size:  8
activation_checkpointing: enabled
smoke_test:       true
```

How to read that:

- `val_bpb: 2.645305` is the validation score for this short run
- `peak_vram_mb: 2985.3` means the smoke test used about 3 GB of VRAM
- `num_params_M: 50.3` means the model had about 50.3 million parameters
- `smoke_test: true` confirms this was only a validation pass, not a full five-minute experiment

## Step 7: Run a Real Training Experiment

Once the smoke test works, run:

```powershell
uv run train.py
```

This performs the same overall workflow, but now training continues for the full time budget defined in `prepare.py`:

```python
TIME_BUDGET = 300
```

That means the training phase targets 300 seconds, or 5 minutes.

The important habit is:

- use `--smoke-test` when validating setup
- use plain `uv run train.py` when recording a real experiment

## Step 8: What Counts as Success?

A successful first run means:

- `prepare.py` completed
- `train.py --smoke-test` completed
- `train.py` can start and run without CUDA errors or OOM failures
- you get a final `val_bpb` number

At that point, the repo is operational.

You do not need a "good" score yet. You just need a reproducible baseline.

## Step 9: What Happens After the First Successful Run?

This is where `autoresearch` becomes interesting.

The baseline workflow is:

1. Keep `prepare.py` fixed.
2. Let your agent edit `train.py`.
3. Run another experiment.
4. Compare `val_bpb` against the baseline.
5. Keep changes that improve the score.

As the user, you usually do not hand-edit the model in a loop. Instead, you point your coding agent at `program.md`.

Example prompt:

```text
Read program.md and start one experiment from the current baseline. Make only the smallest change you think is worth testing, run it, and summarize whether val_bpb improved.
```

Now the repo becomes a closed loop:

- you define the research behavior in `program.md`
- the agent edits `train.py`
- the model trains and evaluates
- the agent decides what to try next

## Common Questions

### Why run `prepare.py` only once?

Because dataset download and tokenizer training are setup work. Once the cached files exist, future training runs can reuse them.

### What file should the agent modify?

Only `train.py`.

That keeps experiments focused and makes diffs easy to review.

### What metric should I compare?

Use `val_bpb`.

Lower is better.

### Why does batch size change across GPUs?

Because this version probes the hardware and picks a configuration that fits your VRAM while still training efficiently.

### Why is the Windows version different from the original repo?

The original upstream project assumes an NVIDIA/Linux/H100-oriented runtime. This repo has been adapted for Windows and consumer RTX GPUs by using a more portable attention/runtime path.

## Minimal First-Day Checklist

If you want the shortest practical version of this guide, do this:

```powershell
cd C:\Users\xliup\OneDrive\Documents\codex\autoresearch
python -m pip install uv
uv sync
uv run prepare.py
uv run train.py --smoke-test
uv run train.py
```

If all of that works, you are ready to start autonomous experiments.

## Where to Look Next

- Read `program.md` if you want to run this as an agent-driven research loop.
- Read `train.py` if you want to understand or change the baseline model.
- Read `README.md` for the shorter project overview.

The most important milestone is not "beat the benchmark." It is "get one clean run, understand the output, and establish a baseline you can iterate on."
