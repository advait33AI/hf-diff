"""
Tests for HFDiff.

Note: Tests that call the HF API require internet access.
Run with: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock
from hfdiff.core import ModelInfo
from hfdiff.extractors.architecture import extract_architecture, _estimate_parameters
from hfdiff.extractors.size import extract_size_info
from hfdiff.extractors.benchmarks import extract_benchmarks
from hfdiff.display import _fmt_number, _fmt_size, _fmt_val, _winner_arrow, print_comparison


# ═══════════════════════════════════════════════════════════
# Unit Tests (no API needed)
# ═══════════════════════════════════════════════════════════

class TestFormatters:
    def test_fmt_number_billions(self):
        assert _fmt_number(7_000_000_000) == "7.00B"

    def test_fmt_number_millions(self):
        assert _fmt_number(110_000_000) == "110.0M"

    def test_fmt_number_thousands(self):
        assert _fmt_number(30_000) == "30.0K"

    def test_fmt_number_small(self):
        assert _fmt_number(512) == "512"

    def test_fmt_number_none(self):
        assert _fmt_number(None) == "—"

    def test_fmt_size_gb(self):
        assert _fmt_size(2048.0) == "2.00 GB"

    def test_fmt_size_mb(self):
        assert _fmt_size(420.5) == "420.5 MB"

    def test_fmt_size_none(self):
        assert _fmt_size(None) == "—"

    def test_fmt_val_bool(self):
        assert _fmt_val(True) == "✅"
        assert _fmt_val(False) == "❌"

    def test_fmt_val_none(self):
        assert _fmt_val(None) == "—"

    def test_winner_arrow_higher(self):
        assert _winner_arrow(100, 50) == " ◀"
        assert _winner_arrow(50, 100) == " ▶"

    def test_winner_arrow_lower_better(self):
        assert _winner_arrow(100, 50, higher_better=False) == " ▶"
        assert _winner_arrow(50, 100, higher_better=False) == " ◀"

    def test_winner_arrow_equal(self):
        assert _winner_arrow(50, 50) == "  ="

    def test_winner_arrow_none(self):
        assert _winner_arrow(None, 50) == ""


class TestArchitectureExtractor:
    def test_bert_config(self):
        config = {
            "model_type": "bert",
            "architectures": ["BertForMaskedLM"],
            "num_hidden_layers": 12,
            "hidden_size": 768,
            "num_attention_heads": 12,
            "intermediate_size": 3072,
            "max_position_embeddings": 512,
            "vocab_size": 30522,
        }
        info = ModelInfo(model_id="test-bert")
        extract_architecture(info, config)

        assert info.model_type == "bert"
        assert info.architecture_class == "BertForMaskedLM"
        assert info.num_layers == 12
        assert info.hidden_size == 768
        assert info.num_attention_heads == 12
        assert info.intermediate_size == 3072
        assert info.max_position_embeddings == 512

    def test_gpt2_config(self):
        config = {
            "model_type": "gpt2",
            "architectures": ["GPT2LMHeadModel"],
            "n_layer": 12,
            "n_embd": 768,
            "n_head": 12,
            "n_positions": 1024,
            "vocab_size": 50257,
        }
        info = ModelInfo(model_id="test-gpt2")
        extract_architecture(info, config)

        assert info.model_type == "gpt2"
        assert info.num_layers == 12
        assert info.hidden_size == 768
        assert info.num_attention_heads == 12
        assert info.max_position_embeddings == 1024

    def test_llama_config(self):
        config = {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 11008,
            "max_position_embeddings": 4096,
            "vocab_size": 32000,
        }
        info = ModelInfo(model_id="test-llama")
        extract_architecture(info, config)

        assert info.num_layers == 32
        assert info.hidden_size == 4096
        assert info.num_key_value_heads == 8

    def test_vision_config(self):
        config = {
            "model_type": "vit",
            "architectures": ["ViTForImageClassification"],
            "num_hidden_layers": 12,
            "hidden_size": 768,
            "num_attention_heads": 12,
            "image_size": 224,
            "patch_size": 16,
            "num_channels": 3,
            "num_labels": 1000,
        }
        info = ModelInfo(model_id="test-vit")
        extract_architecture(info, config)

        assert info.extra_arch["image_size"] == 224
        assert info.extra_arch["patch_size"] == 16

    def test_clip_config(self):
        config = {
            "model_type": "clip",
            "architectures": ["CLIPModel"],
            "text_config": {
                "hidden_size": 512,
                "num_hidden_layers": 12,
                "num_attention_heads": 8,
            },
            "vision_config": {
                "hidden_size": 768,
                "num_hidden_layers": 12,
                "num_attention_heads": 12,
                "image_size": 224,
                "patch_size": 32,
            },
        }
        info = ModelInfo(model_id="test-clip")
        extract_architecture(info, config)

        assert info.extra_arch["text_hidden_size"] == 512
        assert info.extra_arch["vision_hidden_size"] == 768
        assert info.extra_arch["vision_image_size"] == 224

    def test_encoder_decoder_config(self):
        config = {
            "model_type": "t5",
            "architectures": ["T5ForConditionalGeneration"],
            "d_model": 512,
            "num_heads": 8,
            "encoder_layers": 6,
            "decoder_layers": 6,
            "d_ff": 2048,
            "vocab_size": 32128,
        }
        info = ModelInfo(model_id="test-t5")
        extract_architecture(info, config)

        assert info.hidden_size == 512
        assert info.extra_arch["encoder_layers"] == 6
        assert info.extra_arch["decoder_layers"] == 6


class TestSizeExtractor:
    def test_size_estimation(self):
        info = ModelInfo(model_id="test")
        info.num_parameters = 110_000_000  # 110M
        info.has_safetensors = True
        extract_size_info(info)

        assert info.safetensors_size_mb is not None
        assert info.safetensors_size_mb > 200  # ~210 MB for 110M FP16
        assert info.estimated_vram_fp16_mb is not None
        assert info.estimated_vram_int8_mb < info.estimated_vram_fp16_mb
        assert info.estimated_vram_int4_mb < info.estimated_vram_int8_mb

    def test_no_params(self):
        info = ModelInfo(model_id="test")
        extract_size_info(info)
        assert info.safetensors_size_mb is None


class TestBenchmarkExtractor:
    def test_extract_benchmarks(self):
        info = ModelInfo(model_id="test")
        info.eval_results = [
            {
                "task": "text-classification",
                "dataset": "glue/sst2",
                "metrics": [
                    {"name": "accuracy", "value": 0.923},
                    {"name": "f1", "value": 0.912},
                ],
            },
        ]
        extract_benchmarks(info)
        assert "glue/sst2/accuracy" in info.benchmarks
        assert info.benchmarks["glue/sst2/accuracy"] == 0.923

    def test_empty_benchmarks(self):
        info = ModelInfo(model_id="test")
        extract_benchmarks(info)
        assert info.benchmarks == {}


class TestParameterEstimation:
    def test_bert_base(self):
        # BERT-base: ~110M params
        estimated = _estimate_parameters(
            hidden_size=768, num_layers=12,
            intermediate_size=3072, vocab_size=30522,
        )
        # Should be roughly in the right ballpark (85M-150M)
        assert 50_000_000 < estimated < 200_000_000

    def test_gpt2_small(self):
        estimated = _estimate_parameters(
            hidden_size=768, num_layers=12,
            intermediate_size=3072, vocab_size=50257,
        )
        assert 50_000_000 < estimated < 250_000_000


class TestDisplayComparison:
    def test_print_comparison_runs(self, capsys):
        """Just verify it doesn't crash."""
        info_a = ModelInfo(model_id="model-a")
        info_a.model_type = "bert"
        info_a.num_parameters = 110_000_000
        info_a.num_layers = 12
        info_a.hidden_size = 768
        info_a.downloads = 50_000_000

        info_b = ModelInfo(model_id="model-b")
        info_b.model_type = "bert"
        info_b.num_parameters = 66_000_000
        info_b.num_layers = 6
        info_b.hidden_size = 768
        info_b.downloads = 10_000_000

        extract_size_info(info_a)
        extract_size_info(info_b)

        print_comparison(info_a, info_b)
        captured = capsys.readouterr()
        assert "ARCHITECTURE" in captured.out
        assert "SIZE & MEMORY" in captured.out


# ═══════════════════════════════════════════════════════════
# Integration Tests (require internet)
# ═══════════════════════════════════════════════════════════

@pytest.mark.skipif(
    True,  # Set to False to run integration tests
    reason="Integration tests require internet access"
)
class TestIntegration:
    def test_compare_bert(self):
        from hfdiff import compare
        a, b = compare("bert-base-uncased", "distilbert-base-uncased")
        assert a.num_parameters is not None
        assert b.num_parameters is not None
        assert a.num_parameters > b.num_parameters
