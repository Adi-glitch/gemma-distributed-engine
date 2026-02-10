import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import src.distributed.process_group_manager as pgm
from src.distributed.tp_communications import (
    ReduceFromModelParallelRegion, 
    GatherFromModelParallelRegion, 
    linear_with_all_reduce, 
    linear_with_async_all_reduce
)

def apply_tensor_parallel(model):
    pgm_env = pgm.process_group_manager
    tp_size = pgm_env.tp_world_size
    tp_rank = pgm_env.tp_rank

    def _replace_linear(module, name, style, gather_output=False):
        if not hasattr(module, name): return
        
        # 1. Get the existing (loaded) layer
        old_layer = getattr(module, name)
        
        # 2. Create the new (empty) TP layer
        if style == "column":
            if old_layer.out_features % tp_size != 0: return
            new_layer = ColumnParallelLinear(
                old_layer.in_features, old_layer.out_features,
                bias=old_layer.bias is not None, gather_output=gather_output
            )
            
            # --- COPY LOGIC (COLUMN) ---
            with torch.no_grad():
                # Split Weight along Dim 0 (Output Features)
                # old weight: [out_features, in_features]
                w_shards = old_layer.weight.split(old_layer.out_features // tp_size, dim=0)
                new_layer.weight.data.copy_(w_shards[tp_rank])
                
                # Split Bias along Dim 0
                if old_layer.bias is not None:
                    b_shards = old_layer.bias.split(old_layer.out_features // tp_size, dim=0)
                    new_layer.bias.data.copy_(b_shards[tp_rank])

        elif style == "row":
            if old_layer.in_features % tp_size != 0: return
            new_layer = RowParallelLinear(
                old_layer.in_features, old_layer.out_features,
                bias=old_layer.bias is not None
            )
            
            # --- COPY LOGIC (ROW) ---
            with torch.no_grad():
                # Split Weight along Dim 1 (Input Features)
                # old weight: [out_features, in_features]
                w_shards = old_layer.weight.split(old_layer.in_features // tp_size, dim=1)
                new_layer.weight.data.copy_(w_shards[tp_rank])
                
                # Copy Bias (Replicated, not split for RowParallel)
                if old_layer.bias is not None:
                    new_layer.bias.data.copy_(old_layer.bias)

        elif style == "vocab":
            new_layer = VocabParallelEmbedding(
                old_layer.num_embeddings, old_layer.embedding_dim
            )
            
            # --- COPY LOGIC (VOCAB) ---
            with torch.no_grad():
                # Split Weight along Dim 0 (Vocab Size)
                # old weight: [vocab_size, emb_dim]
                w_shards = old_layer.weight.split(old_layer.num_embeddings // tp_size, dim=0)
                new_layer.weight.data.copy_(w_shards[tp_rank])
        
        # 3. Replace
        setattr(module, name, new_layer)

    # 1. Embeddings
    _replace_linear(model, "embedding", "vocab")
    _replace_linear(model, "final_proj", "column", gather_output=True)

    # 2. Blocks
    for i, block in enumerate(model.decoder_layers):
        # Attention
        _replace_linear(block.att, "q_proj", "column")
        
        # KV Logic: Only split if we have enough groups
        if block.att.num_kv_groups >= tp_size and block.att.num_kv_groups % tp_size == 0:
            _replace_linear(block.att, "k_proj", "column")
            _replace_linear(block.att, "v_proj", "column")
        else:
            if i == 0: print(f"TP: Replicating KV heads (Groups {block.att.num_kv_groups} < TP {tp_size})")

        _replace_linear(block.att, "out_proj", "row")

        # MLP
        _replace_linear(block.ff, "up_proj", "column")
        _replace_linear(block.ff, "gate_proj", "column")
        _replace_linear(block.ff, "down_proj", "row")

    return model

class ColumnParallelLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=False, gather_output=False):
        super().__init__()
        self.tp_size = pgm.process_group_manager.tp_world_size
        self.tp_rank = pgm.process_group_manager.tp_rank
        self.out_features = out_features
        self.gather_output = gather_output
        self.output_size_per_partition = out_features // self.tp_size
        self.weight = nn.Parameter(torch.Tensor(self.output_size_per_partition, in_features))
        self.bias = nn.Parameter(torch.Tensor(self.output_size_per_partition)) if bias else None
        self.reset_parameters()
    def reset_parameters(self):
        nn.init.normal_(self.weight, std=0.02)
        if self.bias is not None: nn.init.zeros_(self.bias)
    def forward(self, x):
        #output = F.linear(x, self.weight, self.bias)
        output = linear_with_all_reduce(x, self.weight, self.bias)
        if self.gather_output:
            output = GatherFromModelParallelRegion.apply(output)
        return output

class RowParallelLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=False):
        super().__init__()
        self.tp_size = pgm.process_group_manager.tp_world_size
        self.tp_rank = pgm.process_group_manager.tp_rank
        self.input_size_per_partition = in_features // self.tp_size
        self.weight = nn.Parameter(torch.Tensor(out_features, self.input_size_per_partition))
        self.bias = nn.Parameter(torch.Tensor(out_features)) if bias else None
        self.reset_parameters()
    def reset_parameters(self):
        nn.init.normal_(self.weight, std=0.02)
        if self.bias is not None: nn.init.zeros_(self.bias)
    def forward(self, x):
        output_parallel = F.linear(x, self.weight)
        output = ReduceFromModelParallelRegion.apply(output_parallel)
        if self.bias is not None: output = output + self.bias
        return output

class VocabParallelEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.tp_size = pgm.process_group_manager.tp_world_size
        self.tp_rank = pgm.process_group_manager.tp_rank
        self.vocab_start_index = (num_embeddings // self.tp_size) * self.tp_rank
        self.vocab_end_index = self.vocab_start_index + (num_embeddings // self.tp_size)
        self.weight = nn.Parameter(torch.Tensor(num_embeddings // self.tp_size, embedding_dim))
        self.reset_parameters()
    def reset_parameters(self):
        nn.init.normal_(self.weight, std=0.02)
    def forward(self, x):
        input_mask = (x < self.vocab_start_index) | (x >= self.vocab_end_index)
        masked_input = x.clone() - self.vocab_start_index
        masked_input[input_mask] = 0
        output_parallel = F.embedding(masked_input, self.weight)
        output_parallel[input_mask, :] = 0.0
        output = ReduceFromModelParallelRegion.apply(output_parallel)
        return output