import os
import tiktoken
import numpy as np
import torch
from datasets import load_dataset
from tqdm.auto import tqdm

def prepare_data(dataset_name, data_dir):
    """Downloads and tokenizes the dataset if not already present."""
    if not os.path.exists(data_dir):
        os.makedirs(data_dir, exist_ok=True)

    train_path = os.path.join(data_dir, "train.bin")
    val_path = os.path.join(data_dir, "validation.bin")

    if os.path.exists(train_path) and os.path.exists(val_path):
        print("Data already tokenized. Skipping...")
        return

    print(f"Downloading {dataset_name}...")
    ds = load_dataset(dataset_name)
    enc = tiktoken.get_encoding("gpt2")

    def process(example):
        ids = enc.encode_ordinary(example['text'])
        return {'ids': ids, 'len': len(ids)}

    print("Tokenizing data...")
    tokenized = ds.map(process, remove_columns=['text'], desc="Tokenizing splits", num_proc=8)

    for split, dset in tokenized.items():
        arr_len = np.sum(dset['len'], dtype=np.uint64)
        filename = os.path.join(data_dir, f'{split}.bin')
        dtype = np.uint16
        arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))
        
        idx = 0
        total_batches = 1024
        for batch_idx in tqdm(range(total_batches), desc=f'Writing {filename}'):
            batch = dset.shard(num_shards=total_batches, index=batch_idx, contiguous=True).with_format('numpy')
            arr_batch = np.concatenate(batch['ids'])
            arr[idx : idx + len(arr_batch)] = arr_batch
            idx += len(arr_batch)
        arr.flush()

def get_batch(split, train_config, block_size):
    """Retrieves a batch of data from the memmap files."""
    data_dir = train_config['data_dir']
    batch_size = train_config['batch_size']
    device = train_config['device']
    
    filename = os.path.join(data_dir, f'{split}.bin')

    if not os.path.exists(filename) and split == 'val':
        filename = os.path.join(data_dir, 'validation.bin')

    data = np.memmap(filename, dtype=np.uint16, mode='r')
    
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    
    if 'cuda' in device:
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y