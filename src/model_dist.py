import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config_dist import GEMMA3_CONFIG_270M, TRAIN_CONFIG
import src.distributed.process_group_manager as pgm

def compute_rope_params(head_dim, theta_base=10_000, context_length=4096, dtype=torch.float32):
    assert head_dim % 2 == 0, "Embedding dimension must be even"
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2, dtype=dtype)[: (head_dim // 2)].float().to('cpu') / head_dim))
    positions = torch.arange(context_length, dtype=dtype)
    angles = positions[:, None] * inv_freq[None, :]
    angles = torch.cat([angles, angles], dim=1)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    return cos, sin

def apply_rope(x, cos, sin):
    batch_size, num_heads, seq_len, head_dim = x.shape
    assert head_dim % 2 == 0, "Head dimension must be even"
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2 :]
    cos = cos[:seq_len, :].unsqueeze(0).unsqueeze(0)
    sin = sin[:seq_len, :].unsqueeze(0).unsqueeze(0)
    rotated = torch.cat((-x2, x1), dim=-1)
    x_rotated = (x * cos) + (rotated * sin)
    return x_rotated.to(dtype=x.dtype)

class RMSNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-6, bias=False):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.zeros(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim)) if bias else None

    def forward(self, x):
        input_dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x_f * torch.rsqrt(var + self.eps)
        out = x_norm * (1.0 + self.scale.float())
        if self.shift is not None:
            out = out + self.shift.float()
        return out.to(input_dtype)

class GroupedQueryAttention(nn.Module):
    def __init__(self, config, head_dim=None, qk_norm=False, query_pre_attn_scalar=None, dtype=None):
        super().__init__()

        self.hidden_size = config["emb_dim"]
        self.num_heads = config["n_heads"]
        self.num_kv_groups = config["n_kv_groups"]
        self.head_dim = head_dim if head_dim is not None else self.hidden_size // self.num_heads
        self.scaling = (query_pre_attn_scalar if query_pre_attn_scalar else self.head_dim) ** -0.5

        # --- Distributed Config ---
        tp_size = pgm.process_group_manager.tp_world_size
        tp_rank = pgm.process_group_manager.tp_rank

        # 1. Determine Local Counts
        assert self.num_heads % tp_size == 0, f"Query Heads ({self.num_heads}) must be divisible by TP ({tp_size})"
        self.num_local_heads = self.num_heads // tp_size

        # Universal KV Logic:
        # If we can split KV heads evenly, we do. (Sharding)
        # If we can't (KV < TP), we keep them all. (Replication)
        if self.num_kv_groups >= tp_size:
            assert self.num_kv_groups % tp_size == 0, f"KV Groups {self.num_kv_groups} not divisible by TP {tp_size}"
            self.num_local_kv_heads = self.num_kv_groups // tp_size
            self.kv_replication_mode = False
        else:
            self.num_local_kv_heads = self.num_kv_groups
            self.kv_replication_mode = True

        # 2. Layer Definitions
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_groups * self.head_dim, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_groups * self.head_dim, bias=False, dtype=dtype)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False, dtype=dtype)

        self.q_norm = RMSNorm(self.head_dim, eps=1e-6) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=1e-6) if qk_norm else None

        # 3. Pre-compute the Routing Map (The "Universal" Fix)
        # Goal: Create a list of indices `[0, 0, 1, 1...]` that maps each LOCAL Query Head to the correct LOCAL KV Head.
        
        # A. Which Global Query Heads does this GPU own?
        # e.g., TP=4, Heads=8. Rank 0 owns [0, 1]. Rank 1 owns [2, 3].
        global_q_indices = list(range(tp_rank * self.num_local_heads, (tp_rank + 1) * self.num_local_heads))

        # B. Which Global KV Head corresponds to each Query Head?
        # GQA Ratio = 8 // 2 = 4. Q0-3 -> KV0. Q4-7 -> KV1.
        gqa_ratio = self.num_heads // self.num_kv_groups
        needed_global_kv_indices = [q // gqa_ratio for q in global_q_indices]

        # C. Where are those KV Heads located locally?
        local_kv_indices_list = []
        for global_k in needed_global_kv_indices:
            if not self.kv_replication_mode:
                # Sharding Mode: We only hold a subset of KV heads.
                # Rank 0 holds KV [0, 1]. Rank 1 holds KV [2, 3].
                # We need to subtract the offset to find the local index.
                offset = tp_rank * self.num_local_kv_heads
                local_k = global_k - offset
            else:
                # Replication Mode: We hold ALL KV heads.
                # Global Index IS the Local Index.
                local_k = global_k
            
            # Sanity Check (Should never fail if math is right)
            assert 0 <= local_k < self.num_local_kv_heads, f"Rank {tp_rank} needs Global KV {global_k} but only has local range 0-{self.num_local_kv_heads-1}"
            local_kv_indices_list.append(local_k)

        # Register as a buffer so it moves to GPU automatically with the model
        self.register_buffer(
            "kv_routing_indices", 
            torch.tensor(local_kv_indices_list, dtype=torch.long), 
            persistent=False
        )

    def forward(self, x, mask, cos, sin):
        b, seq_length, _ = x.shape
        
        # 1. Projections
        # Shape: [b, seq, local_heads, dim] -> [b, local_heads, seq, dim]
        queries = self.q_proj(x).view(b, seq_length, self.num_local_heads, self.head_dim).transpose(1, 2)
        keys = self.k_proj(x).view(b, seq_length, self.num_local_kv_heads, self.head_dim).transpose(1, 2)
        values = self.v_proj(x).view(b, seq_length, self.num_local_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm: queries = self.q_norm(queries)
        if self.k_norm: keys = self.k_norm(keys)

        # 2. RoPE (Apply to the raw source heads to save compute)
        queries = apply_rope(queries, cos, sin)
        keys = apply_rope(keys, cos, sin)

        # 3. Universal Selection
        # Instead of if/else logic, we just use the pre-computed routing map.
        # keys shape before: [b, num_available_kv_heads, seq, dim]
        # keys shape after:  [b, num_local_q_heads, seq, dim]
        # This implicitly handles broadcast (MQA), repeat (GQA), and 1-to-1 (MHA).
        
        keys = keys.index_select(1, self.kv_routing_indices)
        values = values.index_select(1, self.kv_routing_indices)

        # 4. Attention
        queries = queries * self.scaling
        attn_scores = queries @ keys.transpose(2, 3)
        attn_scores = attn_scores.masked_fill(mask, -torch.inf)
        attn_weights = torch.softmax(attn_scores, dim=-1)

        context = (attn_weights @ values).transpose(1, 2).reshape(b, seq_length, self.num_local_heads * self.head_dim)
        return self.out_proj(context)

class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up_proj = nn.Linear(config["emb_dim"], config["hidden_dim"], dtype=config["dtype"], bias=False)
        self.gate_proj = nn.Linear(config["emb_dim"], config["hidden_dim"], dtype=config["dtype"], bias=False)
        self.down_proj = nn.Linear(config["hidden_dim"], config["emb_dim"], dtype=config["dtype"], bias=False)

    def forward(self, x):
        x_fc1 = self.up_proj(x)
        x_fc2 = self.gate_proj(x)
        x = nn.functional.gelu(x_fc2, approximate="tanh") * x_fc1
        return self.down_proj(x)

class TransformerBlock(nn.Module):
    def __init__(self, config, attn_type):
        super().__init__()
        self.attn_type = attn_type
        self.att = GroupedQueryAttention(config,
            head_dim=config["head_dim"], qk_norm=config["qk_norm"],
            query_pre_attn_scalar=config["query_pre_attn_scalar"], dtype=config["dtype"]
        )
        self.ff = FeedForward(config)
        self.input_layernorm = RMSNorm(config["emb_dim"], eps=1e-6)
        self.post_attention_layernorm = RMSNorm(config["emb_dim"], eps=1e-6)
        self.pre_feedforward_layernorm = RMSNorm(config["emb_dim"], eps=1e-6)
        self.post_feedforward_layernorm = RMSNorm(config["emb_dim"], eps=1e-6)

    def forward(self, x, mask_global, mask_local, cos_global, sin_global, cos_local, sin_local):
        shortcut = x
        x = self.input_layernorm(x)
        
        if self.attn_type == "sliding_attention":
            attn_mask, cos, sin = mask_local, cos_local, sin_local
        else:
            attn_mask, cos, sin = mask_global, cos_global, sin_global

        x = shortcut + self.post_attention_layernorm(self.att(x, attn_mask, cos, sin))
        
        shortcut = x
        x = shortcut + self.post_feedforward_layernorm(self.ff(self.pre_feedforward_layernorm(x)))
        return x

class Gemma3Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model_config = config

        self.vocab_size = config["vocab_size"]
        self.hidden_size = config["emb_dim"]
        self.num_heads = config["n_heads"]
        self.num_kv_heads = config["n_kv_groups"]
        self.head_dim = self.hidden_size // self.num_heads
        self.num_layers = len(config["layer_types"])

        self.embedding = nn.Embedding(self.vocab_size, self.hidden_size, dtype=config["dtype"])
        self.decoder_layers = nn.ModuleList([TransformerBlock(config, t) for t in config["layer_types"]])
        self.final_norm = RMSNorm(self.hidden_size, eps=1e-6)
        self.final_proj = nn.Linear(self.hidden_size, self.vocab_size, bias=False, dtype=config["dtype"])

        # RoPE buffers
        cos_local, sin_local = compute_rope_params(self.head_dim, config["rope_local_base"], config["context_length"])
        cos_global, sin_global = compute_rope_params(self.head_dim, config["rope_base"], config["context_length"])
        self.register_buffer("cos_local", cos_local, persistent=False)
        self.register_buffer("sin_local", sin_local, persistent=False)
        self.register_buffer("cos_global", cos_global, persistent=False)
        self.register_buffer("sin_global", sin_global, persistent=False)

    def _create_masks(self, seq_len, device):
        ones = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
        mask_global = torch.triu(ones, diagonal=1)
        far_past = torch.triu(ones, diagonal=self.model_config["sliding_window"]).T
        mask_local = mask_global | far_past
        return mask_global, mask_local

    def forward(self, input_ids, targets=None):
        b, seq_len = input_ids.shape
        x = self.embedding(input_ids) * (self.hidden_size ** 0.5)
        mask_global, mask_local = self._create_masks(seq_len, x.device)

        for layer in self.decoder_layers:
            x = layer(x, mask_global, mask_local, self.cos_global, self.sin_global, self.cos_local, self.sin_local)

        x = self.final_norm(x)
        logits = self.final_proj(x.to(self.model_config["dtype"]))
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.model_config["context_length"]:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
