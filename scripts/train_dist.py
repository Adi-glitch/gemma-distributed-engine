import os
import inspect
import json
import time
import datetime
import argparse
from tqdm import tqdm

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, SequentialLR, CosineAnnealingLR
import time

from contextlib import nullcontext

from configs.config_dist import GEMMA3_CONFIG_270M, TRAIN_CONFIG, DISTRIBUTED
from src.model_dist import Gemma3Model 
from src.dataset import prepare_data, get_batch

from src.distributed.process_group_manager import setup_process_group_manager
from src.distributed.tensor_parallel import apply_tensor_parallel
from src.distributed.data_parallel import DataParallelBucket
from src.distributed.checkpoint import CheckpointManager
from src.utils import set_all_seed, average_loss_across_dp, Logger, log_model_stats, log_memory_stats
import src.distributed.process_group_manager as pgm
from datetime import timedelta

def main():
    # 1. Determine Precision (BFloat16 for H100/A100)
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
        print("Using BFloat16 Mixed Precision")
    else:
        dtype = torch.float16
        print("Using Float16 Mixed Precision")

    # 2. Init Distributed
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    dist_config = DISTRIBUTED
    
    # Validation
    assert world_size == dist_config["tp_size"] * dist_config["dp_size"], \
        f"World size ({world_size}) != TP ({dist_config['tp_size']}) * DP ({dist_config['dp_size']})"

    backend = "nccl"
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group(
        world_size=world_size, 
        backend=backend, 
        timeout=timedelta(minutes=60)
    )

    # 3. Setup Grid
    setup_process_group_manager(
        tp_size=dist_config["tp_size"], 
        dp_size=dist_config["dp_size"]
    )
    
    is_master = (pgm.process_group_manager.global_rank == 0)

    # Initialize Logger
    logger = Logger("logs")
    logger.log(f"Process {local_rank} started.")

    # 4. Model & Data
    if is_master:
        print(f"[{datetime.datetime.now()}] Master Rank: Starting data preparation (this may take 10-20 mins)...")
        prepare_data(TRAIN_CONFIG["dataset_name"], TRAIN_CONFIG["data_dir"])
        print(f"[{datetime.datetime.now()}] Master Rank: Data preparation complete!")
    
    print(f"[Rank {local_rank}] Waiting for data preparation to finish...")
    dist.barrier() 
    print(f"[Rank {local_rank}] Barrier passed! Starting training...")
    
    set_all_seed(42) 
    
    model = Gemma3Model(GEMMA3_CONFIG_270M)
    
    resume_checkpoint = "checkpoints/checkpoint_step45000.pt" 
    if os.path.exists(resume_checkpoint):
        if is_master:
            print(f"--- Resuming from {resume_checkpoint} ---")
            print("Loading weights into model (Warm Start)...")
        
        # Load to CPU first
        ckpt = torch.load(resume_checkpoint, map_location="cpu")
        
        # Load only the model weights
        model.load_state_dict(ckpt['model'])
        
        if is_master:
            print("Weights loaded successfully!")

    # 5. Apply Parallelism
    model = apply_tensor_parallel(model)
    model.to(dtype).to(device)
    model = DataParallelBucket(model)

    # Log Model Stats
    if is_master: print("\n--- Model Sharding Stats ---")
    log_model_stats(logger, model)
    if is_master: print("----------------------------\n")

    # 6. Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAIN_CONFIG["learning_rate"])
    grad_acc_steps = TRAIN_CONFIG.get("gradient_accumulation_steps", 1)

    num_updates = TRAIN_CONFIG["max_iters"] // grad_acc_steps
    warmup_updates = TRAIN_CONFIG["warmup_steps"] // grad_acc_steps
    
    scheduler_warmup = LinearLR(optimizer, total_iters=warmup_updates)
    scheduler_decay = CosineAnnealingLR(optimizer, T_max=num_updates - warmup_updates, eta_min=TRAIN_CONFIG["min_lr"])
    scheduler = SequentialLR(optimizer, schedulers=[scheduler_warmup, scheduler_decay], milestones=[warmup_updates])
    
    # 7. Checkpointer
    ckpt_manager = CheckpointManager(model, optimizer, "checkpoints")

    # 8. Training Loop
    model.train()
    torch.cuda.reset_peak_memory_stats()
    training_start_time = time.time()

    # Evaluation Helper
    @torch.no_grad()
    def evaluate():
        model.eval()
        losses = []
        for _ in range(20): # Check 20 batches
            X, Y = get_batch("val", TRAIN_CONFIG, TRAIN_CONFIG["block_size"])
            # Apply mixed precision to eval too
            with torch.amp.autocast(device_type="cuda", dtype=dtype):
                _, loss = model(X, Y)
            losses.append(loss.item())
        avg_loss = sum(losses) / len(losses)
        return average_loss_across_dp(avg_loss, "cuda")

    for step in range(TRAIN_CONFIG["max_iters"]):
        t0 = time.time()
        
        # --- Gradient Accumulation Logic ---
        is_sync_step = ((step + 1) % grad_acc_steps == 0)
        
        if not is_sync_step and hasattr(model, 'no_sync'):
            sync_context = model.no_sync()
        else:
            sync_context = nullcontext()
        
        # Ensure correct seeding for data loader per step
        step_seed = step * 100 + pgm.process_group_manager.dp_rank
        set_all_seed(step_seed)
        
        X, Y = get_batch("train", TRAIN_CONFIG, TRAIN_CONFIG["block_size"])
        
        with sync_context:
            # Mixed Precision Autocast
            with torch.amp.autocast(device_type="cuda", dtype=dtype):
                _, loss = model(X, Y)
                loss = loss / grad_acc_steps
            
            loss.backward()
        
        # Capture Activation Memory (Peak) at Step 0 and 10
        if step == 0 or step == 10:
            log_memory_stats(logger, step=step+1, tag="Activations+Weights")

        if is_sync_step:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
            model.reset()
            
            # Logging
            if is_master and (step + 1) % 10 == 0:
                t1 = time.time()
                dt = t1 - t0
                loss_val = loss.item() * grad_acc_steps
                lr = scheduler.get_last_lr()[0]
                
                msg = f"Step {step+1} | Loss: {loss_val:.4f} | Time: {dt*1000:.2f}ms | LR: {lr:.6f}"
                logger.log(msg, print_to_console=True)

        # --- Evaluation & Checkpointing ---
        if (step + 1) % TRAIN_CONFIG["eval_iters"] == 0:
            val_loss = evaluate()
            model.train()
            
            if is_master:
                msg = f"Step {step+1} | Validation Loss: {val_loss:.4f}"
                logger.log(msg, print_to_console=True)
                logger.log(f"Saved checkpoint: step {step+1}", print_to_console=False)
            
            ckpt_manager.save_checkpoint(step+1, val_loss)

    if is_master:
        total_duration = time.time() - training_start_time

        formatted_time = str(datetime.timedelta(seconds=int(total_duration)))
        
        msg = f"--- Training Finished in {formatted_time} ---"
        logger.log(msg, print_to_console=True)

    dist.destroy_process_group()

if __name__ == "__main__":
    main()