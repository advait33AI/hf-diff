from setuptools import setup, find_packages
from pathlib import Path

long_description = (Path(__file__).parent / "README.md").read_text(encoding="utf-8")

setup(
    name="hfdiff",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Compare any two Hugging Face models side-by-side — architecture, size, tokenizer, benchmarks.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/hfdiff",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "huggingface_hub>=0.14.0",
    ],
    entry_points={
        "console_scripts": [
            "hfdiff=hfdiff.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="huggingface model-comparison transformers llm diff",
)
