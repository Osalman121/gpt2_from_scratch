# scripts/train.py
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from torch.utils.data import DataLoader
from models.gpt2_model import GPT2FromScratch
from models.gpt2_blocks import GPT2Config
import time
from models.tinystories_dataset import TinyStoriesTokenDataset
# 1. Device selection: Use GPU if available, else CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 2. Load the preprocessed dataset
obj = torch.load("data/tinystories_tokenized.pt")
dataset = TinyStoriesTokenDataset({"input_ids": obj["input_ids"]}, block_size=obj["block_size"])
BATCH_SIZE = 8  # Adjust for your GPU/CPU; lower if you get out-of-memory errors

dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

# 3. Initialize model and config (set to small values for speed)
config = GPT2Config(
    vocab_size=50257,
    block_size=256,   # Set equal to your preprocessing block size!
    n_layer=8,       # Start small, increase if your GPU can handle it
    n_head=8,
    n_embd=256
)
model = GPT2FromScratch(config).to(device)

# 4. Setup optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

# 5. Training loop
NUM_EPOCHS = 5  # Start with 2 for testing, increase as needed

for epoch in range(1, NUM_EPOCHS + 1):
    t0 = time.time()
    model.train()
    total_loss = 0.0
    for batch, (inputs, targets) in enumerate(dataloader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        logits, loss = model(inputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if batch % 100 == 0:
            print(f"Epoch {epoch} Batch {batch} Loss: {loss.item():.4f}")

    epoch_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch} Average loss: {epoch_loss:.4f} (Time: {time.time() - t0:.1f} sec)")

    # Save checkpoint at end of each epoch
    torch.save(model.state_dict(), f"outputs/checkpoints/gpt2_epoch{epoch}.pt")
    print(f"Checkpoint saved: outputs/checkpoints/gpt2_epoch{epoch}.pt")