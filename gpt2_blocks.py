import torch
import torch.nn as nn
import math

class GPT2Config:
    def __init__(self, vocab_size=50257, block_size=256, n_layer=8, n_head=8, n_embd=256):
        self.vocab_size = vocab_size      # Size of tokenizer vocab
        self.block_size = block_size      # Length of each input sequence
        self.n_layer = n_layer            # Number of basic transformer blocks (# times to stack transformer blocks)
        self.n_head = n_head              # Number of self-attention heads
        self.n_embd = n_embd              # Hidden dimension (features per token)

class GPT2Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)           # creates the token 
        self.pos_emb   = nn.Embedding(config.block_size, config.n_embd)           # positional embeddings

    def forward(self, idx):
        b, t = idx.shape
        token_embeddings = self.token_emb(idx)                                    # shape: [batch, time, n_embd]
        position_indices = torch.arange(t, device=idx.device).unsqueeze(0)        # shape: [1, time]
        position_embeddings = self.pos_emb(position_indices)                      # shape: [1, time, n_embd]
        return token_embeddings + position_embeddings
class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head

        # Key, Query, Value projection layers (all-at-once for efficiency)
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(0.1)
        self.resid_dropout = nn.Dropout(0.1)
        
        # Causal mask to make sure each position only attends to previous (and itself)
        self.register_buffer("mask", torch.tril(torch.ones(config.block_size, config.block_size)))
        
    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)                   # [B, T, 3*C]
        q, k, v = qkv.split(C, dim=2)          # Each: [B, T, C]

        # Split into heads
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2) # [B, n_head, T, head_dim]
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
    
        # Scaled dot-product attention
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)          # [B, n_head, T, T]
        att = att.masked_fill(self.mask[:T, :T] == 0, float('-inf'))        # causal mask
        att = torch.softmax(att, dim=-1)
        att = self.attn_dropout(att)
    
        y = att @ v                    # [B, n_head, T, head_dim]
        y = y.transpose(1, 2).contiguous().view(B, T, C)                   # [B, T, C]
        y = self.resid_dropout(self.c_proj(y))
        return y
class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.fc2 = nn.Linear(4 * config.n_embd, config.n_embd)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(0.1)
    def forward(self, x):
        return self.dropout(self.fc2(self.act(self.fc1(x))))
class Block(nn.Module):
    """Transformer block: LN, CausalSelfAttention, residual, LN, MLP, residual."""
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # norm, attn, residual
        x = x + self.mlp(self.ln2(x))    # norm, mlp, residual
        return x