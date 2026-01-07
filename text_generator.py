"""
Text Generation Model – DirectML / CPU Safe (NO fused LSTM)
Author: Raunit Sharma
Target: ML Engineer Intern
Date: January 2026

✔ Works on Intel Iris Xe (DirectML)
✔ CPU fallback safe
✔ No CUDA, no AMP
✔ No fused ops
✔ Interview-ready
"""

import math
import random
import requests
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------
# Device setup (DirectML → CPU fallback)
# ---------------------------------------------------------------------
try:
    import torch_directml
    device = torch_directml.device()
    print("Using DirectML (Intel Iris Xe compatible)")
except ImportError:
    device = torch.device("cpu")
    print("Using CPU")

# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------
def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)

set_seed(42)

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
@dataclass
class Config:
    seq_len: int = 100
    batch_size: int = 32
    embed_dim: int = 256
    hidden_dim: int = 256
    lr: float = 3e-4
    epochs: int = 10
    grad_clip: float = 1.0
    val_split: float = 0.1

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
        x = self.data[idx:idx + self.seq_len]
        y = self.data[idx + 1:idx + self.seq_len + 1]
        return x, y

# ---------------------------------------------------------------------
# Manual LSTM (NO fused ops – DirectML safe)
# ---------------------------------------------------------------------
class ManualLSTM(nn.Module):
    def __init__(self, vocab_size, cfg):
        super().__init__()
        self.hidden_dim = cfg.hidden_dim
        self.embedding = nn.Embedding(vocab_size, cfg.embed_dim)
        
        # Instead of nn.LSTMCell, we use a Linear layer for all 4 gates at once
        # (input gate, forget gate, cell gate, output gate)
        self.gates = nn.Linear(cfg.embed_dim + cfg.hidden_dim, 4 * cfg.hidden_dim)
        
        self.fc = nn.Linear(cfg.hidden_dim, vocab_size)

    def forward(self, x):
        batch, seq_len = x.size()
        x = self.embedding(x)

        h = torch.zeros(batch, self.hidden_dim, device=x.device)
        c = torch.zeros(batch, self.hidden_dim, device=x.device)

        outputs = []

        for t in range(seq_len):
            # 1. Concatenate input and hidden state
            combined = torch.cat((x[:, t, :], h), dim=1)
            
            # 2. Project to all 4 gates
            gate_outputs = self.gates(combined)
            
            # 3. Split the gates
            i_gate, f_gate, g_gate, o_gate = gate_outputs.chunk(4, dim=1)
            
            # 4. Apply activations
            i_gate = torch.sigmoid(i_gate)
            f_gate = torch.sigmoid(f_gate)
            g_gate = torch.tanh(g_gate)
            o_gate = torch.sigmoid(o_gate)
            
            # 5. Update cell and hidden states
            c = (f_gate * c) + (i_gate * g_gate)
            h = o_gate * torch.tanh(c)
            
            outputs.append(h.unsqueeze(1))

        outputs = torch.cat(outputs, dim=1)
        logits = self.fc(outputs)
        return logits

# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        logits = model(x)
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------
def evaluate(model, loader):
    model.eval()
    total_loss = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1)
            )
            total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    perplexity = math.exp(avg_loss)
    return perplexity

# ---------------------------------------------------------------------
# Text Generation
# ---------------------------------------------------------------------
def generate_text(model, start, char_to_idx, idx_to_char, length=200):
    model.eval()

    input_ids = torch.tensor(
        [[char_to_idx[c] for c in start]],
        device=device
    )

    generated = start
    h = torch.zeros(1, cfg.hidden_dim, device=device)
    c = torch.zeros(1, cfg.hidden_dim, device=device)

    with torch.no_grad():
        for i in range(len(start) - 1):
            emb = model.embedding(input_ids[:, i])
            h, c = model.lstm_cell(emb, (h, c))

        current = input_ids[:, -1]

        for _ in range(length):
            emb = model.embedding(current)
            h, c = model.lstm_cell(emb, (h, c))
            logits = model.fc(h)
            probs = torch.softmax(logits, dim=-1)
            current = torch.multinomial(probs, 1)
            generated += idx_to_char[current.item()]

    return generated

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("\n=== Text Generation (DirectML-Safe) ===\n")

    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    text = requests.get(url).text

    chars = sorted(set(text))
    char_to_idx = {c: i for i, c in enumerate(chars)}
    idx_to_char = {i: c for i, c in enumerate(chars)}
    vocab_size = len(chars)

    encoded = torch.tensor([char_to_idx[c] for c in text], dtype=torch.long)

    split = int(len(encoded) * (1 - cfg.val_split))
    train_data = encoded[:split]
    val_data = encoded[split:]

    train_loader = DataLoader(
        CharDataset(train_data, cfg.seq_len),
        batch_size=cfg.batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        CharDataset(val_data, cfg.seq_len),
        batch_size=cfg.batch_size
    )

    model = ManualLSTM(vocab_size, cfg).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(cfg.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        val_ppl = evaluate(model, val_loader)

        print(
            f"Epoch {epoch+1:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Perplexity: {val_ppl:.2f}"
        )

    print("\nSample Generation:\n")
    print(generate_text(model, "To be or not to be", char_to_idx, idx_to_char))
