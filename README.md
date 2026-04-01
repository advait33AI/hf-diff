<div align="center">

# 🔍 HFDiff

### Compare Any Two Hugging Face Models Side-by-Side

**One function. Two models. Full comparison.**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Colab Ready](https://img.shields.io/badge/Google%20Colab-ready-orange.svg)](#-google-colab)
[![No GPU Needed](https://img.shields.io/badge/GPU-not%20needed-brightgreen.svg)](#)

<br>

```python
from hfdiff import compare

compare("bert-base-uncased", "distilbert-base-uncased")
```

```
╔══════════════════════════════════════════════════════════════╗
║              🔍 HFDiff — Model Comparison                  ║
╚══════════════════════════════════════════════════════════════╝

  🏗️  ARCHITECTURE
                      │  bert-base-uncased │ distilbert-base │
  ────────────────────┼────────────────────┼─────────────────┤
          Parameters  │             110.0M │           66.0M │
              Layers  │                 12 │               6 │
         Hidden Size  │                768 │             768 │
     Attention Heads  │                 12 │              12 │

  💾 SIZE & MEMORY
          VRAM (FP16) │           262.3 MB │        157.4 MB │ ▶
          VRAM (INT4) │            65.6 MB │         39.3 MB │ ▶

  ⚡ QUICK VERDICT
  📏 bert-base-uncased is 1.7x larger than distilbert
  ⚡ distilbert needs less VRAM (157 MB vs 262 MB FP16)
```

**HFDiff** instantly compares any two models on the [Hugging Face Hub](https://huggingface.co/models) — architecture, size, memory requirements, tokenizer, and benchmarks. No downloads needed. Works in Colab, terminal, and as a Python library.

[Quick Start](#-quick-start) · [Colab](#-google-colab) · [What It Compares](#-what-it-compares) · [Examples](#-examples) · [CLI](#-command-line)

</div>

---

## 🤔 The Problem

You're choosing between two HF models and want to know:

- *"How many parameters does each have?"*
- *"Will it fit on my GPU?"*
- *"Which tokenizer does it use?"*
- *"Which one scores better on benchmarks?"*

Currently you'd open two browser tabs, dig through model cards, read config.json files, and do mental math on VRAM. **HFDiff does all of this in one line.**

---

## 🚀 Quick Start

### Install

```bash
pip install hfdiff
```

Or from source:

```bash
git clone https://github.com/yourusername/hfdiff.git
cd hfdiff
pip install -e .
```

### Use

```python
from hfdiff import compare

# Compare any two models — that's it!
a, b = compare("bert-base-uncased", "distilbert-base-uncased")
```

The `compare()` function fetches both models from the HF Hub, extracts all metadata, and prints a formatted comparison table. It also returns the two `ModelInfo` objects for programmatic access:

```python
print(a.num_parameters)          # 110000000
print(a.estimated_vram_fp16_mb)  # 262.3
print(a.vocab_size)              # 30522
print(a.benchmarks)              # {'glue/sst2/accuracy': 0.923, ...}
```

---

## 📒 Google Colab

The fastest way to try HFDiff — no installation on your machine:

```python
# In a Colab cell:
!pip install hfdiff -q

from hfdiff import compare

# Compare LLMs
compare("meta-llama/Llama-3.2-1B", "Qwen/Qwen2.5-1.5B")

# Compare vision models
compare("google/vit-base-patch16-224", "microsoft/swin-tiny-patch4-window7-224")

# Compare audio models
compare("openai/whisper-small", "openai/whisper-large-v3")
```

See `examples/colab_quickstart.py` for a ready-to-run notebook.

---

## 📊 What It Compares

| Section | Details |
|---|---|
| **📋 General Info** | Model type, architecture class, pipeline task, library, license, downloads, likes |
| **🏗️ Architecture** | Parameters, layers, hidden size, attention heads, KV heads (GQA), intermediate size, max sequence length, encoder/decoder details, vision config (image size, patch size), audio config (mel bins, sample rate) |
| **💾 Size & Memory** | Disk size, estimated RAM, estimated VRAM at FP16/INT8/INT4, safetensors/GGUF/ONNX availability |
| **📝 Tokenizer** | Tokenizer type (BPE, WordPiece, SentencePiece), vocab size, max length, padding side, all special tokens |
| **📊 Benchmarks** | All evaluation metrics from model cards (accuracy, F1, BLEU, ROUGE, etc.) |
| **⚡ Verdict** | Auto-generated summary: size ratio, context length, popularity, VRAM comparison |

### Supported Model Types

HFDiff works with **any model on HF Hub**:

- **Text**: BERT, GPT-2, T5, LLaMA, Mistral, Qwen, Falcon, Phi, Gemma
- **Vision**: ViT, Swin, DeiT, CLIP (vision encoder)
- **Audio**: Whisper, Wav2Vec2, HuBERT
- **Multimodal**: CLIP, LLaVA, BLIP (extracts both text and vision configs)
- **Encoder-Decoder**: T5, BART, mBART, MarianMT

---

## 💡 Examples

### LLMs — LLaMA vs Mistral

```python
compare("meta-llama/Llama-3.2-1B", "mistralai/Mistral-7B-v0.1")
```

### Vision — ViT vs Swin Transformer

```python
compare("google/vit-base-patch16-224", "microsoft/swin-tiny-patch4-window7-224")
```

### Audio — Whisper Small vs Large

```python
compare("openai/whisper-small", "openai/whisper-large-v3")
```

### Multimodal — CLIP Base vs Large

```python
compare("openai/clip-vit-base-patch32", "openai/clip-vit-large-patch14")
```

### Encoder-Decoder — T5 Small vs Base

```python
compare("google-t5/t5-small", "google-t5/t5-base")
```

### Same Family — Size Comparison

```python
compare("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-7B")
```

---

## 💻 Command Line

HFDiff also works as a CLI tool:

```bash
hfdiff bert-base-uncased distilbert-base-uncased
hfdiff meta-llama/Llama-3.2-1B mistralai/Mistral-7B-v0.1
hfdiff openai/whisper-small openai/whisper-large-v3
```

---

## 🔧 Programmatic Access

The returned `ModelInfo` objects give you structured access to everything:

```python
from hfdiff import compare

a, b = compare("bert-base-uncased", "distilbert-base-uncased")

# Architecture
print(a.num_parameters)        # 110000000
print(a.num_layers)            # 12
print(a.hidden_size)           # 768
print(a.num_attention_heads)   # 12

# Size & Memory
print(a.safetensors_size_mb)       # 209.8
print(a.estimated_vram_fp16_mb)    # 262.3
print(a.estimated_vram_int4_mb)    # 65.6

# Tokenizer
print(a.vocab_size)            # 30522
print(a.tokenizer_type)        # "WordPiece"
print(a.special_tokens)        # {'cls_token': '[CLS]', ...}

# Benchmarks
print(a.benchmarks)            # {'glue/sst2/accuracy': 0.923, ...}

# Metadata
print(a.downloads)             # 50000000
print(a.license)               # "apache-2.0"
print(a.has_safetensors)       # True
print(a.has_gguf)              # False
```

---

## 📁 Project Structure

```
hfdiff/
├── hfdiff/
│   ├── __init__.py              # Package entry point
│   ├── core.py                  # compare() function + ModelInfo dataclass
│   ├── display.py               # Console table renderer
│   ├── cli.py                   # Command line interface
│   └── extractors/
│       ├── architecture.py      # Layers, heads, hidden size (all model types)
│       ├── size.py              # Disk/RAM/VRAM estimation
│       ├── tokenizer.py         # Vocab, type, special tokens
│       └── benchmarks.py        # Eval results from model cards
├── tests/
│   └── test_hfdiff.py           # Unit + integration tests
├── examples/
│   └── colab_quickstart.py      # Ready-to-run Colab notebook
├── setup.py
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🧮 How VRAM Estimation Works

HFDiff estimates memory requirements using parameter count:

| Precision | Formula | Example (7B model) |
|---|---|---|
| FP32 | params × 4 bytes | ~28 GB |
| FP16/BF16 | params × 2 bytes | ~14 GB |
| INT8 | params × 1 byte | ~7 GB |
| INT4 | params × 0.5 bytes | ~3.5 GB |

A 25% overhead is added for KV cache and activations. These are estimates — actual usage depends on batch size, sequence length, and framework.

---

## 🤝 Contributing

Contributions welcome! Some ideas:

- 📊 Add speed benchmark comparison (tokens/sec)
- 🌐 Add Gradio/Streamlit web UI
- 📄 Add HTML report export
- 🔄 Add multi-model comparison (3+ models)
- 📈 Add historical download trend comparison

---

## 📄 License

MIT License — see [LICENSE](LICENSE).

---

<div align="center">

**Compare before you commit.**

*Built for the Hugging Face community.*

</div>
