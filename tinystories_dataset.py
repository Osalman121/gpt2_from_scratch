import torch
from torch.utils.data import Dataset

class TinyStoriesTokenDataset(Dataset):
    def __init__(self, encodings, block_size):
        self.input_ids = encodings['input_ids']
        self.block_size = block_size
        self.examples = []
        for ids in self.input_ids:
            for i in range(0, len(ids) - block_size, block_size):
                inpt = ids[i:i+block_size]
                tgt = ids[i+1:i+1+block_size]
                if len(tgt) == block_size:
                    self.examples.append((inpt, tgt))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        inpt, tgt = self.examples[idx]
        return torch.tensor(inpt), torch.tensor(tgt)