# Distributed Gemma3 Pretraining Engine

A from-scratch distributed pretraining engine for a Gemma3-style language model (~270M parameters), supporting **Tensor Parallelism (TP)** and **Data Parallelism (DP)** with bucketed gradient synchronization.

---

## Features

- **Tensor Parallelism** — Column, Row, and Vocab parallel linear layers with correct forward/backward communication
- **Data Parallelism** — Bucketed async all-reduce for overlapping compute and gradient communication
- **Grouped Query Attention (GQA)** — Universal KV routing that handles MQA, GQA, and MHA under any TP config
- **Sliding Window + Full Attention** — Alternating local/global attention layers as in Gemma3
- **Mixed Precision** — BFloat16 (A100/H100) or Float16 with `torch.amp.autocast`
- **Gradient Accumulation** — With proper `no_sync` context to skip unnecessary all-reduces
- **Checkpointing** — Gathers sharded TP weights and saves a single standard checkpoint
- **Per-rank Logging** — Each GPU writes its own log file; sequential console printing for clean output

---

## Architecture

```
world_size = tp_size × dp_size

Grid layout (dp_size=2, tp_size=4):
         TP0  TP1  TP2  TP3
  DP0  [  0    1    2    3  ]
  DP1  [  4    5    6    7  ]
```

### Model: Gemma3 (~270M params)

| Hyperparameter  | Value   |
| --------------- | ------- |
| Embedding dim   | 640     |
| Attention heads | 8       |
| KV groups       | 1 (MQA) |
| Head dim        | 80      |
| FFN hidden dim  | 2048    |
| Layers          | 18      |
| Sliding window  | 512     |
| Context length  | 32768   |
| Vocab size      | 50304   |

Layer pattern (repeat ×3): `5× sliding_attention → 1× full_attention`

---

## Project Structure

```
.
├── configs/
│   └── config_dist.py          # Model, training, and distributed configs
├── src/
│   ├── model_dist.py           # Gemma3Model, GQA, RoPE, RMSNorm, FeedForward
│   ├── dataset.py              # Data download, tokenization, get_batch
│   ├── utils.py                # Logger, seeding, loss averaging, memory stats
│   └── distributed/
│       ├── process_group_manager.py  # TP/DP process group setup
│       ├── tensor_parallel.py        # apply_tensor_parallel, ColumnParallel, RowParallel, VocabParallel
│       ├── tp_communications.py      # CopyToModelParallelRegion, ReduceFrom..., Gather..., async all-reduce
│       ├── data_parallel.py          # DataParallelBucket with bucketed async all-reduce
│       ├── bucket.py                 # Bucket and BucketManager
│       └── checkpoint.py             # CheckpointManager (gather shards → save)
├── scripts/
│   └── train_dist.py               # Main training script

```

---

## Setup

### Requirements

```bash
pip install torch numpy datasets tiktoken tqdm pandas
```

Or:

```bash
pip install -r requirements.txt
```

### Hardware

Tested on **Lambda Labs** multi-GPU instances. Requires at least `tp_size × dp_size` GPUs (default: 8 GPUs — 4 TP × 2 DP).

---

## Configuration

Edit `configs/config_dist.py`:

```python
DISTRIBUTED = {
    "tp_size": 4,   # Number of GPUs per tensor parallel group
    "dp_size": 2,   # Number of data parallel replicas
}

TRAIN_CONFIG = {
    "learning_rate": 6e-4,
    "max_iters": 45000,
    "warmup_steps": 1000,
    "min_lr": 6e-5,
    "batch_size": 32,
    "block_size": 256,
    "gradient_accumulation_steps": 32,
    ...
}
```

---

## Training

### Single Node (8 GPUs)

```bash
torchrun --nproc_per_node=8 scripts/train_dist.py
```

### Multi-Node

```bash
# Node 0 (master)
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 \
         --master_addr=<NODE0_IP> --master_port=29500 scripts/train_dist.py

# Node 1
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 \
         --master_addr=<NODE0_IP> --master_port=29500 scripts/train_dist.py
```

### Resuming from Checkpoint

Set the checkpoint path in `train_dist.py`:

```python
resume_checkpoint = "checkpoints/checkpoint_step45000.pt"
```

The checkpoint is loaded into the base model **before** `apply_tensor_parallel` is called, so no scatter logic is needed.

---

## Dataset

Uses [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by default. On first run, Rank 0 downloads and tokenizes it (GPT-2 tokenizer via `tiktoken`) into binary `.bin` files. This takes ~10–20 minutes and is skipped on subsequent runs.

To use a different dataset, change `dataset_name` and `data_dir` in `TRAIN_CONFIG`, and ensure your dataset has a `text` field.

---

## Tensor Parallelism Design

| Layer                            | Strategy                                                    | Communication                                        |
| -------------------------------- | ----------------------------------------------------------- | ---------------------------------------------------- |
| `Embedding`                      | Vocab parallel (split vocab dim)                            | `ReduceFromModelParallelRegion` (forward)            |
| `q_proj`, `up_proj`, `gate_proj` | Column parallel                                             | `CopyToModelParallelRegion` (backward all-reduce)    |
| `k_proj`, `v_proj`               | Column parallel if `n_kv_groups ≥ tp_size`, else replicated | —                                                    |
| `out_proj`, `down_proj`          | Row parallel                                                | `ReduceFromModelParallelRegion` (forward all-reduce) |
| `final_proj`                     | Column parallel + `gather_output=True`                      | `GatherFromModelParallelRegion` (forward)            |

**GQA under TP**: A pre-computed `kv_routing_indices` buffer maps each local query head to the correct local KV head, handling MQA/GQA/MHA and sharding vs. replication uniformly via `index_select`.

---

## Checkpoints

Checkpoints are saved to `checkpoints/checkpoint_step{N}.pt` and contain:

```python
{
    'model': full_state_dict,   # Gathered from all TP shards — standard unsharded weights
    'optimizer': ...,
    'step': N,
    'loss': val_loss
}
```

Saving frequency is controlled by `eval_iters` in `TRAIN_CONFIG`.

---

## Logs

Each GPU writes to `logs/rank_{N}.txt`. Memory stats are captured at steps 1 and 11 post-backward to measure activation + weight memory peaks.
