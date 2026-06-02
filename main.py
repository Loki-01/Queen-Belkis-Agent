import torch
from tokenizer.bpe import CharacterTokenizer
from models.transformer import QueenBelkisModel
from training.trainer import Trainer

# 1. Prepare Data
text = "The Queen Belkis was a legendary ruler, known for her wisdom, beauty, and the powerful kingdom she governed."
tokenizer = CharacterTokenizer()
tokenizer.fit(text)

# 2. Setup Model
vocab_size = tokenizer.vocab_size
model = QueenBelkisModel(vocab_size=vocab_size, embed_dim=64, num_layers=2, num_heads=4, max_seq_len=128)
trainer = Trainer(model, tokenizer)

# 3. Simple Training Loop (Example)
data = torch.tensor(tokenizer.encode(text), dtype=torch.long).unsqueeze(0)
x = data[:, :-1]
y = data[:, 1:]

print("Starting training Queen_Belkis_Agent...")
for i in range(100):
    loss = trainer.train_step(x, y)
    if i % 20 == 0:
        print(f"Iteration {i}, Loss: {loss:.4f}")

print("Training finished! The brain is ready.")
