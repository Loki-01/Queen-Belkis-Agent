# 👑 Queen_Belkis_Agent

A professional-grade, character-level Large Language Model (LLM) built from scratch using PyTorch. 🚀

## 📖 Overview
**Queen_Belkis_Agent** is a modular, educational, and extensible framework for exploring the architecture of modern Transformer-based language models. It is designed to demystify how LLMs learn, process, and generate text by implementing the core components—tokenizer, attention mechanisms, and training loops—from the ground up. 🧠

## ⚡ Key Technical Features
- **🧩 Custom Character Tokenizer:** A robust tokenizer that maps raw text to integer sequences for the model.
- **🏗️ Modular Transformer Architecture:** 
    - **Self-Attention:** Implements multi-head self-attention to capture long-range dependencies.
    - **Transformer Blocks:** Modular blocks containing Attention and Feed-Forward layers with LayerNorm.
- **📈 Training Pipeline:** A clean training loop using `AdamW` optimizer and standard cross-entropy loss.
- **🛠️ Production-Ready Structure:** Organized as a scalable Python package, making it easy to swap modules or architectures.

## 📂 Architecture
- `tokenizer/`: BPE-inspired character-level tokenization.
- `models/`: Transformer layers (Attention, MLP, Blocks) implemented in PyTorch.
- `training/`: Training orchestration logic.
- `inference/`: Text generation utilities (WIP).

## 🚀 Getting Started

### 📋 Prerequisites
- Python 3.13+
- PyTorch 

### 💻 Installation
1. Clone the repository.
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### ▶️ Running the Training
To train the model on a sample corpus:
```bash
python main.py
```

## 🎯 Why this Project?
This project serves as a foundational "brain" for intelligent agents. By building it from scratch, I've gained a deep understanding of the tensors, linear algebra, and probability distributions that drive modern generative AI. 🔬

## 📄 License
MIT
