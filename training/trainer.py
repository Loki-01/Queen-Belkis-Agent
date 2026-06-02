import torch
import torch.optim as optim
from models.transformer import QueenBelkisModel
from tokenizer.bpe import CharacterTokenizer
from tqdm import tqdm

class Trainer:
    def __init__(self, model, tokenizer, device='cpu'):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.optimizer = optim.AdamW(model.parameters(), lr=3e-4)

    def train_step(self, x, y):
        self.optimizer.zero_grad()
        logits = self.model(x)
        B, T, C = logits.shape
        loss = torch.nn.functional.cross_entropy(logits.view(B*T, C), y.view(B*T))
        loss.backward()
        self.optimizer.step()
        return loss.item()
