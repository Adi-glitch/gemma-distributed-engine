import os
import time
import datetime
import random
import numpy as np
import torch
import torch.distributed as dist
import src.distributed.process_group_manager as pgm
from src.dataset import get_batch

@torch.no_grad()
def estimate_loss(model, eval_iters, train_config, ctx):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split, train_config, train_config['block_size'])
            with ctx:
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# --- 1. Logging System ---
class Logger:
    def __init__(self, log_dir="logs"):
        self.rank = pgm.process_group_manager.global_rank
        self.log_dir = log_dir
        
        # Create logs directory (only Rank 0 does the mkdir to be safe)
        if self.rank == 0:
            os.makedirs(log_dir, exist_ok=True)
        
        # Sync to ensure folder exists before others write
        dist.barrier()
        
        # Each GPU gets its own log file: logs/rank_0.txt, logs/rank_1.txt...
        self.file_path = os.path.join(log_dir, f"rank_{self.rank}.txt")

    def log(self, msg, print_to_console=False):
        """Writes to file and optionally prints to console."""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        formatted_msg = f"[{timestamp}] {msg}"
        
        # Write to file
        with open(self.file_path, "a") as f:
            f.write(formatted_msg + "\n")
            
        # Print to console (useful for Rank 0 to see progress live)
        if print_to_console:
            print(f"[Rank {self.rank}] {msg}")

# --- 2. Stats Functions ---
def log_model_stats(logger, model):
    """
    Logs the parameter count on THIS specific GPU.
    We use a barrier loop to print sequentially to the console so it looks clean.
    """
    global_rank = pgm.process_group_manager.global_rank
    tp_rank = pgm.process_group_manager.tp_rank
    dp_rank = pgm.process_group_manager.dp_rank
    world_size = dist.get_world_size()

    # Count parameters explicitly on this GPU
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    msg = (f"TP_Rank: {tp_rank} | DP_Rank: {dp_rank} | "
           f"Params: {total_params/1e6:.2f}M | Trainable: {trainable_params/1e6:.2f}M")
    
    # 1. Always log to file
    logger.log(msg)
    
    # 2. Sequential Print to Console (Rank 0, then Rank 1, etc.)
    for i in range(world_size):
        if global_rank == i:
            print(f"[GPU {global_rank}] {msg}")
        dist.barrier()
        time.sleep(0.05) # Tiny pause to prevent text collision

def log_memory_stats(logger, step, tag=""):
    """
    Logs current and Peak memory usage. 
    Ideal for catching 'Activation Memory' spikes during training.
    """
    # Convert to GB
    mem_alloc = torch.cuda.memory_allocated() / 1e9
    max_mem = torch.cuda.max_memory_allocated() / 1e9
    
    msg = f"STEP {step} ({tag}) | Curr Mem: {mem_alloc:.2f}GB | PEAK Mem: {max_mem:.2f}GB"
    
    # Log to file (Console print only if it's Rank 0 to avoid spam)
    logger.log(msg, print_to_console=(pgm.process_group_manager.global_rank == 0))

def set_all_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def average_loss_across_dp(loss, device):
    """
    Averages the loss across all Data Parallel replicas.
    """
    if isinstance(loss, float):
        loss = torch.tensor(loss, device=device)
    
    # We sum the loss across the DP group
    dist.all_reduce(loss, op=dist.ReduceOp.SUM, group=pgm.process_group_manager.dp_group)
    
    # Divide by DP size to get average
    loss /= pgm.process_group_manager.dp_world_size
    return loss.item()


# def print_gpu_stats(model, step=None):
#     """
#     Prints model parameters (only once) and detailed memory usage on the current GPU.
#     """
#     # Get Rank Info
#     global_rank = pgm.process_group_manager.global_rank
#     tp_rank = pgm.process_group_manager.tp_rank
#     dp_rank = pgm.process_group_manager.dp_rank
    
#     # 1. Memory Stats (Converted to GB)
#     mem_alloc = torch.cuda.memory_allocated() / 1e9
#     max_mem = torch.cuda.max_memory_allocated() / 1e9
#     mem_reserved = torch.cuda.memory_reserved() / 1e9
    
#     # 2. Parameter Stats (Only calculate this heavy op if step is None or 0)
#     param_str = ""
#     if step is None or step == 0:
#         param_count = sum(p.numel() for p in model.parameters())
#         trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
#         param_str = f"| Params: {param_count/1e6:.1f}M ({trainable_count/1e6:.1f}M trainable) "

#     # 3. Format the Output
#     tag = "INIT" if step is None else f"STEP {step}"
    
#     print(
#         f"[GPU {global_rank} | TP:{tp_rank} DP:{dp_rank}] {tag} "
#         f"| Mem: {mem_alloc:.2f}GB (Peak: {max_mem:.2f}GB) | Res: {mem_reserved:.2f}GB {param_str}"
#     )