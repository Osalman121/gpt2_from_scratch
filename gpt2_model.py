# models/gpt2_model.py

import torch
import torch.nn as nn
from models.gpt2_blocks import GPT2Config, GPT2Embeddings, Block

class GPT2FromScratch(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed = GPT2Embeddings(config)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)  # initialize weights

    def forward(self, idx, targets=None):
        x = self.embed(idx)                               # [B, T, n_embd]
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                          # [B, T, vocab_size]

        # Optionally compute loss
        loss = None
        if targets is not None:
            B, T, V = logits.shape
            logits = logits.view(B*T, V)
            targets = targets.view(B*T)
            loss = nn.CrossEntropyLoss()(logits, targets)
        return logits, loss

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)