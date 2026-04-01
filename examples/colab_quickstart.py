# ---
# HFDiff — Quick Start in Google Colab
# ---
# Run this entire file in a Colab notebook to compare any two HF models.
# Just change the model names below!

# Step 1: Install
# !pip install hfdiff
# OR if running from source:
# !pip install huggingface_hub

# Step 2: Compare models — just one line!
from hfdiff import compare

# ═══════════════════════════════════════════════════════════
# Example 1: BERT vs DistilBERT (classic comparison)
# ═══════════════════════════════════════════════════════════
a, b = compare("bert-base-uncased", "distilbert-base-uncased")


# ═══════════════════════════════════════════════════════════
# Example 2: LLaMA vs Mistral (LLM comparison)
# ═══════════════════════════════════════════════════════════
# a, b = compare("meta-llama/Llama-3.2-1B", "mistralai/Mistral-7B-v0.1")


# ═══════════════════════════════════════════════════════════
# Example 3: Vision models (ViT vs Swin)
# ═══════════════════════════════════════════════════════════
# a, b = compare("google/vit-base-patch16-224", "microsoft/swin-tiny-patch4-window7-224")


# ═══════════════════════════════════════════════════════════
# Example 4: Audio models (Whisper small vs large)
# ═══════════════════════════════════════════════════════════
# a, b = compare("openai/whisper-small", "openai/whisper-large-v3")


# ═══════════════════════════════════════════════════════════
# Example 5: Multimodal (CLIP variants)
# ═══════════════════════════════════════════════════════════
# a, b = compare("openai/clip-vit-base-patch32", "openai/clip-vit-large-patch14")


# ═══════════════════════════════════════════════════════════
# You can also inspect individual model info:
# ═══════════════════════════════════════════════════════════
# print(a.num_parameters)     # Parameter count
# print(a.num_layers)         # Number of layers
# print(a.vocab_size)         # Vocabulary size
# print(a.benchmarks)         # All benchmarks
# print(a.special_tokens)     # Special tokens
# print(a.estimated_vram_fp16_mb)  # VRAM estimate
