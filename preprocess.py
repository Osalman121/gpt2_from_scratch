import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from datasets import load_dataset, Dataset
from transformers import GPT2TokenizerFast
import torch
from torch.utils.data import Dataset as TorchDataset
import numpy as np

class TinyStoriesTokenDataset(TorchDataset):
    def __init__(self, encodings, block_size):
        self.input_ids = encodings['input_ids']
        self.block_size = block_size
        # Prepare input and target sequences
        self.examples = []
        for ids in self.input_ids:
            # Slide over ids with a stride of block_size
            for i in range(0, len(ids) - block_size, block_size):
                inpt = ids[i:i+block_size]
                tgt = ids[i+1:i+1+block_size]
                if len(tgt) == block_size:  # Make sure not to go out of bounds
                    self.examples.append((inpt, tgt))
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        inpt, tgt = self.examples[idx]
        return torch.tensor(inpt), torch.tensor(tgt)

def preprocess_tinystories(block_size=128):
    print("Loading dataset...")
    ds = load_dataset("roneneldan/TinyStories", split="train[:1%]")  
    print("Loaded", len(ds), "examples")

    # Choose tokenizer
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token  # Important for GPT-style models

    # Tokenize all stories (batched for speed)
    print("Tokenizing stories...")
    def tok(batch):
        return tokenizer(batch["text"], truncation=False)
    encodings = ds.map(tok, batched=True, remove_columns=['text'])

    # Convert to list of example input-target pairs
    torch_ds = TinyStoriesTokenDataset(encodings, block_size=block_size)
    print(f"Prepared {len(torch_ds)} input–target pairs (block size {block_size}).")
    return torch_ds, tokenizer

if __name__ == "__main__":
    # Test preprocessing
    dataset, tokenizer = preprocess_tinystories(block_size=128)
    # Example: save a small sample if you want
    from models.tinystories_dataset import TinyStoriesTokenDataset
    obj = {
    "input_ids": dataset.input_ids,
    "block_size": dataset.block_size
}
torch.save(obj, "data/tinystories_tokenized.pt")
print("Saved tokenized dataset (as raw tensors).")
