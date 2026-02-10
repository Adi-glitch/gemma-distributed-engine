import os
import torch
import torch.distributed as dist
import src.distributed.process_group_manager as pgm
from src.distributed.tensor_parallel import ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding

class CheckpointManager:
    def __init__(self, model, optimizer, out_dir):
        # Unwrap the model to ensure keys are clean (no "module." prefix)
        self.model = model.module if hasattr(model, "module") else model
        
        self.optimizer = optimizer
        self.out_dir = out_dir
        self.tp_group = pgm.process_group_manager.tp_group
        self.tp_rank = pgm.process_group_manager.tp_rank
        self.tp_size = pgm.process_group_manager.tp_world_size

    def save_checkpoint(self, step, loss):
        """
        Gathers all sharded weights to Rank 0 and saves a standard checkpoint.
        """
        # Only log on global master
        if pgm.process_group_manager.global_rank == 0:
            os.makedirs(self.out_dir, exist_ok=True)
            print(f"Saving checkpoint at step {step}...")

        # 1. Gather Model State Dict
        full_state_dict = self._gather_model_state_dict()

        # 2. Save only on Global Rank 0
        if pgm.process_group_manager.global_rank == 0:
            path = os.path.join(self.out_dir, f"checkpoint_step{step}.pt")
            checkpoint = {
                'model': full_state_dict,
                'optimizer': self.optimizer.state_dict(),
                'step': step,
                'loss': loss
            }
            torch.save(checkpoint, path)
            print(f"Checkpoint saved: {path}")

    def _gather_model_state_dict(self):
        """
        Iterates over modules, detects TP layers, and gathers them.
        """
        local_state = self.model.state_dict() 
        full_state = {}

        for name, module in self.model.named_modules():
            if isinstance(module, (ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding)):
                
                # --- 1. Handle Weights ---
                weight_name = f"{name}.weight"
                if weight_name not in local_state: continue
                
                # Gather shards
                local_tensor = local_state[weight_name]
                gathered_tensor = self._gather_tensor(local_tensor, module)
                
                if self.tp_rank == 0:
                    full_state[weight_name] = gathered_tensor.cpu()
                
                # --- 2. Handle Bias (FIXED) ---
                # Safely check if bias exists using getattr
                if getattr(module, "bias", None) is not None:
                    bias_name = f"{name}.bias"
                    
                    # Gather bias if it's split (ColumnParallel), otherwise just copy (RowParallel/Replicated)
                    if isinstance(module, ColumnParallelLinear):
                         full_state[bias_name] = self._gather_tensor(module.bias, module, dim=0).cpu()
                    else:
                         full_state[bias_name] = module.bias.cpu()

        # Copy over all non-TP parameters (norms, etc.)
        if self.tp_rank == 0:
            for k, v in local_state.items():
                if k not in full_state:
                    full_state[k] = v.cpu()
        
        return full_state

    def _gather_tensor(self, tensor, module, dim=None):
        """Helper to gather a tensor across TP group."""
        if self.tp_size == 1:
            return tensor

        # Determine concatenation dimension
        if dim is None:
            if isinstance(module, VocabParallelEmbedding): dim = 0
            elif isinstance(module, ColumnParallelLinear): dim = 0
            elif isinstance(module, RowParallelLinear): dim = 1
        
        # Gather
        tensor_list = [torch.zeros_like(tensor) for _ in range(self.tp_size)]
        dist.all_gather(tensor_list, tensor, group=self.tp_group)
        
        # Concatenate
        return torch.cat(tensor_list, dim=dim)

    # def load_checkpoint(self, path):
    #     """
    #     Loads a standard checkpoint into the sharded model.
    #     Rank 0 loads -> Scatters to TP group.
    #     """
    #     if not os.path.exists(path): return 0

    #     print(f"Loading checkpoint {path}...")
    #     checkpoint = torch.load(path, map_location="cpu")
    #     state_dict = checkpoint['model']
        
    #     # Load logic is complex (Scatter). 
    #     # For this project, we assume you start training from scratch or use 
    #     # `model.load_state_dict` BEFORE applying TP if resuming.
    #     # Implementing full scatter load here is very verbose.
    #     # Recommendation: If resuming, load state_dict into Gemma3Model *before* calling apply_tensor_parallel.
        
    #     return checkpoint['step']