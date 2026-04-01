"""
Tokenizer Extractor — Pulls tokenizer metadata from HF Hub.
"""

import json
from typing import Dict, Any


def extract_tokenizer_info(info, model_id: str) -> None:
    """
    Extract tokenizer information from the model's tokenizer config.

    Parameters
    ----------
    info : ModelInfo
        Model info object to populate.
    model_id : str
        HF model ID.
    """
    from huggingface_hub import hf_hub_download

    # ── Try tokenizer_config.json first ───────────────────────
    try:
        path = hf_hub_download(model_id, "tokenizer_config.json")
        with open(path, "r") as f:
            tok_config = json.load(f)

        info.tokenizer_class = tok_config.get("tokenizer_class", None)
        info.model_max_length = tok_config.get("model_max_length", None)
        info.padding_side = tok_config.get("padding_side", None)

        # Handle very large model_max_length (some models set it to 10^30)
        if info.model_max_length and info.model_max_length > 1_000_000_000:
            info.model_max_length = None

        # Extract special tokens
        special_token_keys = [
            "bos_token", "eos_token", "unk_token", "pad_token",
            "sep_token", "cls_token", "mask_token",
        ]
        for key in special_token_keys:
            val = tok_config.get(key, None)
            if val is not None:
                # Some tokens are stored as dicts with "content" key
                if isinstance(val, dict):
                    val = val.get("content", str(val))
                info.special_tokens[key] = str(val)

    except Exception:
        pass

    # ── Try tokenizer.json for vocab size ─────────────────────
    if info.vocab_size is None:
        try:
            path = hf_hub_download(model_id, "tokenizer.json")
            with open(path, "r") as f:
                tok_data = json.load(f)

            model_data = tok_data.get("model", {})
            vocab = model_data.get("vocab", None)
            if vocab and isinstance(vocab, dict):
                info.vocab_size = len(vocab)

            # Tokenizer type
            tok_type = model_data.get("type", None)
            if tok_type:
                info.tokenizer_type = tok_type

        except Exception:
            pass

    # ── Fallback: get vocab_size from config.json ─────────────
    if info.vocab_size is None and info.config_raw:
        info.vocab_size = info.config_raw.get("vocab_size", None)

    # ── Tokenizer type from class name ────────────────────────
    if info.tokenizer_type is None and info.tokenizer_class:
        class_to_type = {
            "BertTokenizer": "WordPiece",
            "BertTokenizerFast": "WordPiece",
            "GPT2Tokenizer": "BPE",
            "GPT2TokenizerFast": "BPE",
            "LlamaTokenizer": "SentencePiece (BPE)",
            "LlamaTokenizerFast": "SentencePiece (BPE)",
            "T5Tokenizer": "SentencePiece (Unigram)",
            "T5TokenizerFast": "SentencePiece (Unigram)",
            "RobertaTokenizer": "BPE",
            "RobertaTokenizerFast": "BPE",
            "XLMRobertaTokenizer": "SentencePiece (Unigram)",
            "PreTrainedTokenizerFast": "Unknown (Fast)",
            "WhisperTokenizer": "BPE",
            "CLIPTokenizer": "BPE",
        }
        info.tokenizer_type = class_to_type.get(info.tokenizer_class, info.tokenizer_class)
