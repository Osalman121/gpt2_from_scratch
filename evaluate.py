import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from transformers import GPT2TokenizerFast
from models.gpt2_model import GPT2FromScratch
from models.gpt2_blocks import GPT2Config

# ----- Sampling Functions -----
def sample_next_token(logits, temperature=1.0, top_k=None):
    logits = logits / temperature
    if top_k is not None:
        top_k = min(top_k, logits.size(-1))
        top_logits, top_indices = torch.topk(logits, top_k)
        mask = torch.ones_like(logits, dtype=torch.bool)
        mask[top_indices] = False
        logits[mask] = float('-inf')
    probs = torch.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    return next_token.item()

def generate_text(prompt, model, tokenizer, device, max_gen_len=100, temperature=1.0, top_k=None):
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    generated = input_ids
    model.eval()
    with torch.no_grad():
        for _ in range(max_gen_len):
            cur_ids = generated[:, -model.embed.pos_emb.num_embeddings:]  # Crop to block size
            logits, _ = model(cur_ids)
            next_token_logits = logits[0, -1, :]
            next_token_id = sample_next_token(next_token_logits, temperature=temperature, top_k=top_k)
            next_token = torch.tensor([[next_token_id]], device=device)
            generated = torch.cat([generated, next_token], dim=1)
            if next_token_id == tokenizer.eos_token_id:
                break
    return tokenizer.decode(generated[0], skip_special_tokens=True)

# ----- Load Model and Tokenizer -----
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
config = GPT2Config(
    vocab_size=50257,
    block_size=256,    # MUST MATCH what you trained with
    n_layer=8,
    n_head=8,
    n_embd=256
)
model = GPT2FromScratch(config)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

ckpt_path = "outputs/checkpoints/gpt2_epoch5.pt"  # Change if using another checkpoint!
model.load_state_dict(torch.load(ckpt_path, map_location=device))
model.eval()

# ----- Generation Demo -----
prompt = "Once upon a time"  # Customize as you like!

print("\n---- GREEDY SAMPLING ----")
print(generate_text(prompt, model, tokenizer, device, temperature=1.0, top_k=None))

print("\n---- TOP-K (k=40, t=1.0) CREATIVE SAMPLING ----")
print(generate_text(prompt, model, tokenizer, device, temperature=1.0, top_k=40))

print("\n---- TEMPERATURE (t=0.7) MORE DETERMINISTIC ----")
print(generate_text(prompt, model, tokenizer, device, temperature=0.7, top_k=None))

print("\n---- TEMPERATURE (t=1.3), HIGHER DIVERSITY ----")
print(generate_text(prompt, model, tokenizer, device, temperature=1.3, top_k=None))