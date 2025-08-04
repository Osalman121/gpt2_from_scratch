import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import streamlit as st
from transformers import GPT2TokenizerFast
from models.gpt2_model import GPT2FromScratch
from models.gpt2_blocks import GPT2Config

# ---- Sampling functions (same as in evaluate.py) ----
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
            cur_ids = generated[:, -model.embed.pos_emb.num_embeddings:]
            logits, _ = model(cur_ids)
            next_token_logits = logits[0, -1, :]
            next_token_id = sample_next_token(next_token_logits, temperature=temperature, top_k=top_k)
            next_token = torch.tensor([[next_token_id]], device=device)
            generated = torch.cat([generated, next_token], dim=1)
            if next_token_id == tokenizer.eos_token_id:
                break
    return tokenizer.decode(generated[0], skip_special_tokens=True)

# ---- Streamlit UI ----
st.title("TinyStories GPT-2 Demo")

prompt = st.text_area("Enter a story prompt:", "Once upon a time")
max_gen_len = st.slider("Max length", 20, 200, 100)
temperature = st.slider("Temperature", 0.5, 1.5, 1.0)
top_k = st.slider("Top-k (0=Off)", 0, 100, 40)

# ---- Load Model & Tokenizer ----
@st.cache_resource
def load_model_and_tokenizer():
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    config = GPT2Config(
        vocab_size=50257,
        block_size=128, # Adapt if your train config was different
        n_layer=2,
        n_head=2,
        n_embd=64
    )
    model = GPT2FromScratch(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    ckpt_path = os.path.join("checkpoints", "gpt2_epoch4.pt")
    print("Looking for checkpoint at:", os.path.abspath(ckpt_path))

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    return model, tokenizer, device

model, tokenizer, device = load_model_and_tokenizer()

if st.button("Generate Story!"):
    gen = generate_text(
        prompt,
        model,
        tokenizer,
        device,
        max_gen_len=max_gen_len,
        temperature=temperature,
        top_k=top_k if top_k > 0 else None
    )
    st.markdown("**Generated Story:**")
    st.write(gen)