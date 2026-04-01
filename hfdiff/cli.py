"""
CLI entry point for HFDiff.

Usage:
    hfdiff bert-base-uncased distilbert-base-uncased
    hfdiff meta-llama/Llama-3-8B mistralai/Mistral-7B-v0.1
    hfdiff openai/whisper-small openai/whisper-large-v3
"""

import sys


def main():
    """CLI entry point."""
    if len(sys.argv) < 3:
        print()
        print("🔍 HFDiff — Compare Any Two Hugging Face Models")
        print()
        print("Usage:")
        print("  hfdiff <model_a> <model_b>")
        print()
        print("Examples:")
        print("  hfdiff bert-base-uncased distilbert-base-uncased")
        print("  hfdiff meta-llama/Llama-3-8B mistralai/Mistral-7B-v0.1")
        print("  hfdiff openai/whisper-small openai/whisper-large-v3")
        print("  hfdiff google/vit-base-patch16-224 microsoft/swin-tiny-patch4-window7-224")
        print()
        sys.exit(1)

    model_a = sys.argv[1]
    model_b = sys.argv[2]

    from hfdiff import compare
    compare(model_a, model_b)


if __name__ == "__main__":
    main()
