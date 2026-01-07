import math
import random
import requests
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------
def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
@dataclass
class Config:
    seq_len: int = 128
    batch_size: int = 128
    embed_dim: int = 256
    hidden_dim: int = 256
    n_layers: int = 2
    dropout: float = 0.5
    lr: float = 1e-3
    weight_decay: float = 0.1 #0.05
    epochs: int = 20
    grad_clip: float = 1.0
    val_split: float = 0.1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_path: str = "best_model.pt"

cfg = Config()

# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------
class CharDataset(Dataset):
    def __init__(self, data, seq_len):
        self.data = data
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + 1 : idx + self.seq_len + 1]
        return x, y

# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------
class LayerNormLSTM(nn.Module):
    def __init__(self, vocab_size, cfg: Config):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, cfg.embed_dim)
        self.lstm = nn.LSTM(
            cfg.embed_dim,
            cfg.hidden_dim,
            cfg.n_layers,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.ln = nn.LayerNorm(cfg.hidden_dim)
        self.fc = nn.Linear(cfg.hidden_dim, vocab_size)

     
        self.fc.weight = self.embedding.weight

    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.lstm(x, hidden)
        out = self.ln(out)
        logits = self.fc(out)
        return logits, hidden

# ---------------------------------------------------------------------
# Training Utilities
# ---------------------------------------------------------------------
class Trainer:
    def __init__(self, model, cfg: Config):
        self.model = model.to(cfg.device)
        self.cfg = cfg
        self.optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=1
        )
        self.criterion = nn.CrossEntropyLoss()
        self.scaler = torch.amp.GradScaler('cuda')

    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0
        for x, y in loader:
            x, y = x.to(cfg.device), y.to(cfg.device)
            with torch.amp.autocast('cuda'):
                logits, _ = self.model(x)
                loss = self.criterion(logits.view(-1, logits.size(-1)), y.view(-1))

            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total_loss += loss.item()
        
    
        return total_loss / len(loader)

# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------
def evaluate(model, loader) -> Tuple[float, float]:
    model.eval()
    loss_sum = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(cfg.device), y.to(cfg.device)
            logits, _ = model(x)
            loss = criterion(
                logits.view(-1, logits.size(-1)),
                y.view(-1),
            )
            loss_sum += loss.item()

    avg_loss = loss_sum / len(loader)
    perplexity = math.exp(avg_loss)
    bpc = avg_loss / math.log(2)
    return perplexity, bpc

# ---------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------
def sample_next_token(logits, temperature=1.0, top_k=40, top_p=0.9):
    logits = logits / temperature

    if top_k:
        values, _ = torch.topk(logits, top_k)
        logits[logits < values[..., -1, None]] = -float("inf")

    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    sorted_probs[cumulative > top_p] = 0
    probs = torch.zeros_like(probs).scatter_(1, sorted_idx, sorted_probs)

    return torch.multinomial(probs, 1)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Text Generation Model (ML Engineer Intern Assignment) ===")

    # Load data
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    text = requests.get(url).text

    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    char_to_idx = {c: i for i, c in enumerate(chars)}
    idx_to_char = {i: c for i, c in enumerate(chars)}

    encoded = torch.tensor([char_to_idx[c] for c in text], dtype=torch.long)

    split_idx = int(len(encoded) * (1 - cfg.val_split))
    train_data = encoded[:split_idx]
    val_data = encoded[split_idx:]

    train_ds = CharDataset(train_data, cfg.seq_len)
    val_ds = CharDataset(val_data, cfg.seq_len)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=True
    )

    model = LayerNormLSTM(vocab_size, cfg)
    trainer = Trainer(model, cfg)

    best_ppl = float("inf")

    for epoch in range(cfg.epochs):
        train_loss = trainer.train_epoch(train_loader)
        val_ppl, val_bpc = evaluate(model, val_loader)

        trainer.scheduler.step(val_ppl)

        print(
            f"Epoch {epoch+1:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val PPL: {val_ppl:.2f} | "
            f"BPC: {val_bpc:.3f} | "
            f"LR: {trainer.optimizer.param_groups[0]['lr']:.6f}"
        )

        if val_ppl < best_ppl:
            best_ppl = val_ppl
            torch.save({
                "model": model.state_dict(),
                "char_to_idx": char_to_idx,
                "idx_to_char": idx_to_char,
            }, cfg.checkpoint_path)

    print("\nBest model saved.")

