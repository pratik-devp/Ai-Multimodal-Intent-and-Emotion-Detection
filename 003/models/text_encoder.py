"""
Text Encoder Module: DistilBERT with Selective Layer Freezing and Dual-Pooling.
Combines First-Token ([CLS]) and Mask-Aware Mean Token Pooling.
"""

import torch
import torch.nn as nn
from transformers import DistilBertModel


class TextEncoder(nn.Module):
    def __init__(self, hidden_dim=256, freeze_text=False):
        super().__init__()
        self.distilbert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        if freeze_text:
            for p in self.distilbert.parameters():
                p.requires_grad = False
        else:
            for name, param in self.distilbert.named_parameters():
                if any(x in name for x in ["layer.4", "layer.5"]):
                    param.requires_grad = True
                else:
                    param.requires_grad = False

        self.project = nn.Sequential(
            nn.Linear(self.distilbert.config.hidden_size * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

    def forward(self, input_ids, attention_mask):
        out = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        first_token_emb = out.last_hidden_state[:, 0]
        mask_expanded = attention_mask.unsqueeze(-1).expand(out.last_hidden_state.size()).float()
        sum_embeddings = torch.sum(out.last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        mean_emb = sum_embeddings / sum_mask
        text_emb = torch.cat([first_token_emb, mean_emb], dim=1)
        return self.project(text_emb)
