# Contributing to HFDiff

Thanks for your interest! Here's how to contribute.

## Quick Start

```bash
git clone https://github.com/yourusername/hfdiff.git
cd hfdiff
pip install -e .
python -m pytest tests/ -v
```

## How to Contribute

1. **Fork** the repo
2. **Create a branch**: `git checkout -b feature/your-feature`
3. **Make changes** and add tests
4. **Run tests**: `python -m pytest tests/ -v`
5. **Commit**: `git commit -m "feat: description"`
6. **Push** and open a **Pull Request**

## Adding a New Extractor

1. Create a new file in `hfdiff/extractors/`
2. Write an `extract_*` function that takes `ModelInfo` and populates fields
3. Call it from `core.py` → `fetch_model_info()`
4. Add tests in `tests/test_hfdiff.py`

## Ideas for Contributions

- Speed benchmark comparison (tokens/sec)
- Gradio or Streamlit web interface
- HTML report export
- Multi-model comparison (3+ models at once)
- Download trend visualization
- Model carbon footprint estimation

## Code Style

- PEP 8 with type hints
- Docstrings on all public functions
- Keep it simple — one dependency (`huggingface_hub`)
