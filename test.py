import torch
import torch.nn as nn
from dataclasses import dataclass
import requests

# 1. THE EXACT SAME CONFIG USED IN COLAB
@dataclass
class Config:
    seq_len: int = 128
    batch_size: int = 128
    embed_dim: int = 256
    hidden_dim: int = 256
    n_layers: int = 2
    dropout: float = 0.1
    device: str = "cpu"     

cfg = Config()

# 2. THE EXACT SAME MODEL ARCHITECTURE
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

        # Weight tying
        self.fc.weight = self.embedding.weight

    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.lstm(x, hidden)
        out = self.ln(out)
        logits = self.fc(out)
        return logits, hidden

# 3. HELPER FUNCTIONS FOR INFERENCE
def sample_next_token(logits, temperature=0.8):
    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1)

def generate_text(model, start, char_to_idx, idx_to_char, length=300):
    model.eval()
    input_ids = torch.tensor([[char_to_idx[c] for c in start]], device='cpu')
    hidden = None
    generated = start

    with torch.no_grad():
        for i in range(len(start) - 1):
            _, hidden = model(input_ids[:, i:i+1], hidden)
        current = input_ids[:, -1:]
        for _ in range(length):
            logits, hidden = model(current, hidden)
            next_id = sample_next_token(logits[:, -1])
            idx = next_id.item()
            generated += idx_to_char.get(idx, " ")
            current = next_id
    return generated

# 4. LOAD AND TEST
if __name__ == "__main__":
    
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    text = requests.get(url).text
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    char_to_idx = {c: i for i, c in enumerate(chars)}
    idx_to_char = {i: c for i, c in enumerate(chars)}
   
    model = LayerNormLSTM(vocab_size, cfg)
    
    checkpoint = torch.load("best_model.pt", map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    print("--- Model Loaded Successfully ---")
    
    prompt = "ROMEO:"
    print(generate_text(model, prompt, char_to_idx, idx_to_char, length=100))