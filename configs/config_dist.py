import torch

# Model Architecture Configuration
GEMMA3_CONFIG_270M = {
    "vocab_size": 50304,
    "context_length": 32768,
    "emb_dim": 640,
    "n_heads": 8,
    "n_layers": 18,
    "hidden_dim": 2048,
    "head_dim": 80,
    "qk_norm": True,
    "n_kv_groups": 1,
    "rope_local_base": 10_000.0,
    "rope_base": 1_000_000.0,
    "sliding_window": 512,
    "layer_types": [
        "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
        "full_attention",
        "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
        "full_attention",
        "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
        "full_attention"
    ],
    "dtype": torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
    "query_pre_attn_scalar": 256,
}

# Training Hyperparameters
TRAIN_CONFIG = {
    "learning_rate": 6e-4,
    "max_iters": 45000,
    "warmup_steps": 1000,
    "min_lr": 6e-5,
    "eval_iters": 500,
    "batch_size": 32,
    "block_size": 256,
    "gradient_accumulation_steps": 32,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "dataset_name": "roneneldan/TinyStories",
    "data_dir": "data"
}

DISTRIBUTED =  {
    "tp_size": 4,
    "dp_size": 2,
    "backend": "nccl"
}