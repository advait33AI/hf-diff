"""
Architecture Extractor — Pulls architecture details from config.json.

Handles all model types: text (BERT, GPT, T5, LLaMA), vision (ViT, CLIP),
audio (Whisper, Wav2Vec2), and multimodal models.
"""

from typing import Dict, Any

# Mapping of config keys to extract for different model families
ARCHITECTURE_KEYS = {
    # Layers
    "num_layers": [
        "num_hidden_layers", "n_layer", "num_layers", "n_layers",
        "encoder_layers", "decoder_layers", "num_decoder_layers",
    ],
    # Hidden size
    "hidden_size": [
        "hidden_size", "d_model", "n_embd", "hidden_dim",
        "encoder_hidden_size", "embed_dim", "model_dim",
    ],
    # Attention heads
    "num_attention_heads": [
        "num_attention_heads", "n_head", "num_heads",
        "encoder_attention_heads", "decoder_attention_heads",
    ],
    # Intermediate / FFN size
    "intermediate_size": [
        "intermediate_size", "n_inner", "ffn_dim",
        "encoder_ffn_dim", "decoder_ffn_dim", "d_ff",
    ],
    # Max sequence length
    "max_position_embeddings": [
        "max_position_embeddings", "n_positions", "max_seq_len",
        "max_sequence_length", "sliding_window", "max_source_positions",
    ],
    # KV heads (for GQA models like LLaMA 2+)
    "num_key_value_heads": [
        "num_key_value_heads", "num_kv_heads",
    ],
}

# Vision-specific keys
VISION_KEYS = {
    "image_size": ["image_size", "img_size", "resolution"],
    "patch_size": ["patch_size"],
    "num_channels": ["num_channels", "in_channels"],
    "num_classes": ["num_classes", "num_labels"],
}

# Audio-specific keys
AUDIO_KEYS = {
    "num_mel_bins": ["num_mel_bins", "feature_size"],
    "sampling_rate": ["sampling_rate", "sample_rate"],
    "max_source_positions": ["max_source_positions"],
}


def _find_value(config: Dict, key_candidates: list) -> Any:
    """Search config for the first matching key."""
    for key in key_candidates:
        if key in config:
            return config[key]
    return None


def extract_architecture(info, config: Dict[str, Any]) -> None:
    """
    Extract architecture information from a model's config.json.

    Parameters
    ----------
    info : ModelInfo
        Model info object to populate.
    config : dict
        Parsed config.json content.
    """
    # Model type
    info.model_type = config.get("model_type", None)

    # Architecture class
    architectures = config.get("architectures", [])
    if architectures:
        info.architecture_class = architectures[0]

    # Core architecture params
    info.num_layers = _find_value(config, ARCHITECTURE_KEYS["num_layers"])
    info.hidden_size = _find_value(config, ARCHITECTURE_KEYS["hidden_size"])
    info.num_attention_heads = _find_value(config, ARCHITECTURE_KEYS["num_attention_heads"])
    info.intermediate_size = _find_value(config, ARCHITECTURE_KEYS["intermediate_size"])
    info.max_position_embeddings = _find_value(config, ARCHITECTURE_KEYS["max_position_embeddings"])
    info.num_key_value_heads = _find_value(config, ARCHITECTURE_KEYS["num_key_value_heads"])

    # Vocab size (for param estimation if not available)
    vocab_size = config.get("vocab_size", None)

    # Estimate parameters if not already set
    if info.num_parameters is None and info.hidden_size and info.num_layers:
        info.num_parameters = _estimate_parameters(
            hidden_size=info.hidden_size,
            num_layers=info.num_layers,
            intermediate_size=info.intermediate_size,
            vocab_size=vocab_size,
            num_attention_heads=info.num_attention_heads,
        )

    # ── Vision-specific ───────────────────────────────────────
    for attr, keys in VISION_KEYS.items():
        val = _find_value(config, keys)
        if val is not None:
            info.extra_arch[attr] = val

    # Check for nested vision config (CLIP, etc.)
    if "vision_config" in config:
        vc = config["vision_config"]
        for attr, keys in VISION_KEYS.items():
            val = _find_value(vc, keys)
            if val is not None:
                info.extra_arch[f"vision_{attr}"] = val
        for attr, keys in ARCHITECTURE_KEYS.items():
            val = _find_value(vc, keys)
            if val is not None:
                info.extra_arch[f"vision_{attr}"] = val

    # Check for text config (CLIP, multimodal)
    if "text_config" in config:
        tc = config["text_config"]
        for attr, keys in ARCHITECTURE_KEYS.items():
            val = _find_value(tc, keys)
            if val is not None:
                info.extra_arch[f"text_{attr}"] = val

    # ── Audio-specific ────────────────────────────────────────
    for attr, keys in AUDIO_KEYS.items():
        val = _find_value(config, keys)
        if val is not None:
            info.extra_arch[attr] = val

    # Encoder-decoder models (T5, BART, Whisper)
    if "encoder" in config:
        enc = config["encoder"]
        for attr, keys in ARCHITECTURE_KEYS.items():
            val = _find_value(enc, keys)
            if val is not None:
                info.extra_arch[f"encoder_{attr}"] = val

    if "decoder" in config:
        dec = config["decoder"]
        for attr, keys in ARCHITECTURE_KEYS.items():
            val = _find_value(dec, keys)
            if val is not None:
                info.extra_arch[f"decoder_{attr}"] = val

    # Encoder/decoder layers as separate counts
    enc_layers = config.get("encoder_layers") or config.get("num_encoder_layers")
    dec_layers = config.get("decoder_layers") or config.get("num_decoder_layers")
    if enc_layers:
        info.extra_arch["encoder_layers"] = enc_layers
    if dec_layers:
        info.extra_arch["decoder_layers"] = dec_layers


def _estimate_parameters(
    hidden_size: int,
    num_layers: int,
    intermediate_size: int = None,
    vocab_size: int = None,
    num_attention_heads: int = None,
) -> int:
    """
    Rough parameter estimation for transformer models.

    This is approximate — good enough for comparison purposes.
    """
    if intermediate_size is None:
        intermediate_size = hidden_size * 4

    # Attention: Q, K, V, O projections
    attn_params = 4 * hidden_size * hidden_size

    # FFN: two linear layers
    ffn_params = 2 * hidden_size * intermediate_size

    # Layer norm (2 per layer)
    ln_params = 4 * hidden_size

    # Per-layer params
    per_layer = attn_params + ffn_params + ln_params

    # Total transformer blocks
    total = per_layer * num_layers

    # Embedding layer
    if vocab_size:
        total += vocab_size * hidden_size

    return int(total)
