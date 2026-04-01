"""
Core comparison engine — fetches model metadata from Hugging Face Hub
and structures it for comparison.
"""

import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple

from hfdiff.extractors.architecture import extract_architecture
from hfdiff.extractors.size import extract_size_info
from hfdiff.extractors.tokenizer import extract_tokenizer_info
from hfdiff.extractors.benchmarks import extract_benchmarks
from hfdiff.display import print_comparison


@dataclass
class ModelInfo:
    """Structured information about a single HF model."""

    model_id: str
    # General
    pipeline_tag: Optional[str] = None
    library: Optional[str] = None
    license: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    downloads: Optional[int] = None
    likes: Optional[int] = None
    created_at: Optional[str] = None
    last_modified: Optional[str] = None

    # Architecture
    model_type: Optional[str] = None
    num_parameters: Optional[int] = None
    num_layers: Optional[int] = None
    hidden_size: Optional[int] = None
    num_attention_heads: Optional[int] = None
    intermediate_size: Optional[int] = None
    max_position_embeddings: Optional[int] = None
    num_key_value_heads: Optional[int] = None
    architecture_class: Optional[str] = None
    extra_arch: Dict[str, Any] = field(default_factory=dict)

    # Size & Memory
    safetensors_size_mb: Optional[float] = None
    estimated_ram_mb: Optional[float] = None
    estimated_vram_fp16_mb: Optional[float] = None
    estimated_vram_int8_mb: Optional[float] = None
    estimated_vram_int4_mb: Optional[float] = None
    num_files: Optional[int] = None
    has_safetensors: bool = False
    has_gguf: bool = False
    has_onnx: bool = False

    # Tokenizer
    tokenizer_type: Optional[str] = None
    vocab_size: Optional[int] = None
    model_max_length: Optional[int] = None
    special_tokens: Dict[str, str] = field(default_factory=dict)
    padding_side: Optional[str] = None
    tokenizer_class: Optional[str] = None

    # Benchmarks
    benchmarks: Dict[str, Any] = field(default_factory=dict)
    eval_results: List[Dict[str, Any]] = field(default_factory=list)

    # Raw
    config_raw: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


def fetch_model_info(model_id: str) -> ModelInfo:
    """
    Fetch comprehensive model information from HF Hub.

    Parameters
    ----------
    model_id : str
        Hugging Face model ID (e.g., "bert-base-uncased", "meta-llama/Llama-3-8B").

    Returns
    -------
    ModelInfo
        Structured model information.
    """
    from huggingface_hub import HfApi, hf_hub_url, model_info as get_model_info
    from huggingface_hub.utils import RepositoryNotFoundError

    info = ModelInfo(model_id=model_id)
    api = HfApi()

    # ── Step 1: Get model metadata from API ───────────────────
    try:
        model_data = get_model_info(model_id)

        info.pipeline_tag = getattr(model_data, "pipeline_tag", None)
        info.library = getattr(model_data, "library_name", None)
        info.tags = getattr(model_data, "tags", []) or []
        info.downloads = getattr(model_data, "downloads", None)
        info.likes = getattr(model_data, "likes", None)
        info.last_modified = str(getattr(model_data, "last_modified", "")) or None

        created = getattr(model_data, "created_at", None)
        info.created_at = str(created) if created else None

        # License
        card_data = getattr(model_data, "card_data", None)
        if card_data:
            info.license = getattr(card_data, "license", None)
            # Eval results from model card
            eval_results = getattr(card_data, "eval_results", None)
            if eval_results:
                info.eval_results = [
                    {
                        "task": getattr(r, "task_type", None),
                        "dataset": getattr(r, "dataset_name", None) if getattr(r, "dataset_name", None) else (getattr(getattr(r, "dataset", None), "name", None) if getattr(r, "dataset", None) else None),
                        "metrics": [
                            {"name": getattr(m, "type", None) or getattr(m, "name", None), "value": getattr(m, "value", None)}
                            for m in (getattr(r, "metrics", []) or [])
                        ],
                    }
                    for r in eval_results
                ]

        if not info.license:
            for tag in info.tags:
                if tag.startswith("license:"):
                    info.license = tag.split(":", 1)[1]
                    break

        # Safetensors info
        safetensors = getattr(model_data, "safetensors", None)
        if safetensors:
            info.has_safetensors = True
            params = getattr(safetensors, "total", None)
            if params:
                info.num_parameters = params

        # Siblings (files)
        siblings = getattr(model_data, "siblings", None)
        if siblings:
            filenames = [s.rfilename for s in siblings if hasattr(s, "rfilename")]
            info.num_files = len(filenames)
            info.has_safetensors = info.has_safetensors or any(f.endswith(".safetensors") for f in filenames)
            info.has_gguf = any(f.endswith(".gguf") for f in filenames)
            info.has_onnx = any(f.endswith(".onnx") for f in filenames)

    except RepositoryNotFoundError:
        info.errors.append(f"Model '{model_id}' not found on Hugging Face Hub.")
        return info
    except Exception as e:
        info.errors.append(f"Error fetching model info: {str(e)}")

    # ── Step 2: Fetch config.json ─────────────────────────────
    try:
        config_url = hf_hub_url(model_id, "config.json")
        from huggingface_hub import hf_hub_download
        config_path = hf_hub_download(model_id, "config.json")
        with open(config_path, "r") as f:
            config = json.load(f)
        info.config_raw = config
        extract_architecture(info, config)
    except Exception as e:
        info.errors.append(f"Could not fetch config.json: {str(e)}")

    # ── Step 3: Extract size info ─────────────────────────────
    extract_size_info(info)

    # ── Step 4: Fetch tokenizer info ──────────────────────────
    try:
        extract_tokenizer_info(info, model_id)
    except Exception as e:
        info.errors.append(f"Could not fetch tokenizer info: {str(e)}")

    # ── Step 5: Extract benchmarks ────────────────────────────
    extract_benchmarks(info)

    return info


def compare_models(model_a: str, model_b: str) -> Tuple[ModelInfo, ModelInfo]:
    """
    Fetch info for two models and return them.

    Parameters
    ----------
    model_a : str
        First model ID.
    model_b : str
        Second model ID.

    Returns
    -------
    tuple of (ModelInfo, ModelInfo)
    """
    print(f"🔍 Fetching info for: {model_a}")
    info_a = fetch_model_info(model_a)

    print(f"🔍 Fetching info for: {model_b}")
    info_b = fetch_model_info(model_b)

    return info_a, info_b


def compare(model_a: str, model_b: str) -> Tuple[ModelInfo, ModelInfo]:
    """
    Compare two Hugging Face models and print a detailed comparison table.

    This is the main entry point — one function does everything.

    Parameters
    ----------
    model_a : str
        First model ID (e.g., "bert-base-uncased").
    model_b : str
        Second model ID (e.g., "distilbert-base-uncased").

    Returns
    -------
    tuple of (ModelInfo, ModelInfo)
        The two model info objects for further inspection.

    Examples
    --------
    >>> from hfdiff import compare
    >>> a, b = compare("bert-base-uncased", "distilbert-base-uncased")
    """
    info_a, info_b = compare_models(model_a, model_b)
    print_comparison(info_a, info_b)
    return info_a, info_b
