"""
Display Module — Renders comparison tables in the console.

Works in terminal, Colab, and Jupyter notebooks.
Uses pure Python (no rich/tabulate dependency needed).
"""

from typing import Optional, List, Tuple, Any


def _fmt_number(n: Optional[int]) -> str:
    """Format large numbers with commas and suffixes."""
    if n is None:
        return "—"
    if abs(n) >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    elif abs(n) >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    elif abs(n) >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _fmt_size(mb: Optional[float]) -> str:
    """Format MB to human readable."""
    if mb is None:
        return "—"
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB"
    return f"{mb:.1f} MB"


def _fmt_val(v: Any) -> str:
    """Format any value for display."""
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "✅" if v else "❌"
    if isinstance(v, float):
        if abs(v) < 1:
            return f"{v:.4f}"
        return f"{v:.2f}"
    return str(v)


def _winner_arrow(a: Any, b: Any, higher_better: bool = True) -> str:
    """Show which model wins for a metric."""
    if a is None or b is None:
        return ""
    try:
        a_num = float(a) if not isinstance(a, (int, float)) else a
        b_num = float(b) if not isinstance(b, (int, float)) else b
    except (ValueError, TypeError):
        return ""

    if a_num == b_num:
        return "  ="
    if higher_better:
        return " ◀" if a_num > b_num else " ▶"
    else:
        return " ◀" if a_num < b_num else " ▶"


def _print_table(title: str, rows: List[Tuple[str, str, str, str]], name_a: str, name_b: str) -> None:
    """
    Print a formatted comparison table.

    Parameters
    ----------
    title : str
        Section title.
    rows : list of (label, value_a, value_b, winner_arrow)
        Table rows.
    name_a, name_b : str
        Model names for column headers.
    """
    if not rows:
        return

    # Calculate column widths
    label_w = max(len(r[0]) for r in rows)
    label_w = max(label_w, 18)
    val_w = max(
        max((len(r[1]) for r in rows), default=5),
        max((len(r[2]) for r in rows), default=5),
        len(name_a),
        len(name_b),
        10,
    )

    total_w = label_w + 2 * val_w + 13

    # Header
    print()
    print(f"  {title}")
    print(f"  {'─' * total_w}")

    # Column headers
    print(
        f"  {'':>{label_w}}  │ "
        f"{name_a:>{val_w}} │ "
        f"{name_b:>{val_w}} │"
    )
    print(f"  {'─' * label_w}──┼{'─' * (val_w + 1)}─┼{'─' * (val_w + 1)}─┤")

    # Data rows
    for label, va, vb, arrow in rows:
        print(
            f"  {label:>{label_w}}  │ "
            f"{va:>{val_w}} │ "
            f"{vb:>{val_w}} │{arrow}"
        )

    print(f"  {'─' * label_w}──┴{'─' * (val_w + 1)}─┴{'─' * (val_w + 1)}─┘")


def print_comparison(info_a, info_b) -> None:
    """
    Print a comprehensive side-by-side comparison of two models.

    Parameters
    ----------
    info_a, info_b : ModelInfo
        The two models to compare.
    """
    # Truncate model names for display
    name_a = info_a.model_id.split("/")[-1][:25]
    name_b = info_b.model_id.split("/")[-1][:25]

    # ── Title ─────────────────────────────────────────────────
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║              🔍 HFDiff — Model Comparison                  ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print(f"  Model A: {info_a.model_id}")
    print(f"  Model B: {info_b.model_id}")

    # ── Errors ────────────────────────────────────────────────
    for err in info_a.errors:
        print(f"  ⚠️  [{name_a}] {err}")
    for err in info_b.errors:
        print(f"  ⚠️  [{name_b}] {err}")

    # ── General Info ──────────────────────────────────────────
    rows = [
        ("Model Type", _fmt_val(info_a.model_type), _fmt_val(info_b.model_type), ""),
        ("Architecture", _fmt_val(info_a.architecture_class), _fmt_val(info_b.architecture_class), ""),
        ("Pipeline Task", _fmt_val(info_a.pipeline_tag), _fmt_val(info_b.pipeline_tag), ""),
        ("Library", _fmt_val(info_a.library), _fmt_val(info_b.library), ""),
        ("License", _fmt_val(info_a.license), _fmt_val(info_b.license), ""),
        ("Downloads", _fmt_number(info_a.downloads), _fmt_number(info_b.downloads), _winner_arrow(info_a.downloads, info_b.downloads)),
        ("Likes", _fmt_number(info_a.likes), _fmt_number(info_b.likes), _winner_arrow(info_a.likes, info_b.likes)),
    ]
    _print_table("📋 GENERAL INFO", rows, name_a, name_b)

    # ── Architecture ──────────────────────────────────────────
    rows = [
        ("Parameters", _fmt_number(info_a.num_parameters), _fmt_number(info_b.num_parameters), ""),
        ("Layers", _fmt_val(info_a.num_layers), _fmt_val(info_b.num_layers), ""),
        ("Hidden Size", _fmt_val(info_a.hidden_size), _fmt_val(info_b.hidden_size), ""),
        ("Attention Heads", _fmt_val(info_a.num_attention_heads), _fmt_val(info_b.num_attention_heads), ""),
        ("KV Heads (GQA)", _fmt_val(info_a.num_key_value_heads), _fmt_val(info_b.num_key_value_heads), ""),
        ("Intermediate Size", _fmt_val(info_a.intermediate_size), _fmt_val(info_b.intermediate_size), ""),
        ("Max Seq Length", _fmt_val(info_a.max_position_embeddings), _fmt_val(info_b.max_position_embeddings), _winner_arrow(info_a.max_position_embeddings, info_b.max_position_embeddings)),
    ]

    # Add extra architecture info (vision, audio, encoder/decoder)
    all_extra_keys = set(list(info_a.extra_arch.keys()) + list(info_b.extra_arch.keys()))
    for key in sorted(all_extra_keys):
        label = key.replace("_", " ").title()
        va = info_a.extra_arch.get(key)
        vb = info_b.extra_arch.get(key)
        rows.append((label, _fmt_val(va), _fmt_val(vb), ""))

    _print_table("🏗️  ARCHITECTURE", rows, name_a, name_b)

    # ── Size & Memory ─────────────────────────────────────────
    rows = [
        ("Model Size (Disk)", _fmt_size(info_a.safetensors_size_mb), _fmt_size(info_b.safetensors_size_mb), _winner_arrow(info_a.safetensors_size_mb, info_b.safetensors_size_mb, higher_better=False)),
        ("Est. RAM", _fmt_size(info_a.estimated_ram_mb), _fmt_size(info_b.estimated_ram_mb), _winner_arrow(info_a.estimated_ram_mb, info_b.estimated_ram_mb, higher_better=False)),
        ("Est. VRAM (FP16)", _fmt_size(info_a.estimated_vram_fp16_mb), _fmt_size(info_b.estimated_vram_fp16_mb), _winner_arrow(info_a.estimated_vram_fp16_mb, info_b.estimated_vram_fp16_mb, higher_better=False)),
        ("Est. VRAM (INT8)", _fmt_size(info_a.estimated_vram_int8_mb), _fmt_size(info_b.estimated_vram_int8_mb), _winner_arrow(info_a.estimated_vram_int8_mb, info_b.estimated_vram_int8_mb, higher_better=False)),
        ("Est. VRAM (INT4)", _fmt_size(info_a.estimated_vram_int4_mb), _fmt_size(info_b.estimated_vram_int4_mb), _winner_arrow(info_a.estimated_vram_int4_mb, info_b.estimated_vram_int4_mb, higher_better=False)),
        ("Safetensors", _fmt_val(info_a.has_safetensors), _fmt_val(info_b.has_safetensors), ""),
        ("GGUF", _fmt_val(info_a.has_gguf), _fmt_val(info_b.has_gguf), ""),
        ("ONNX", _fmt_val(info_a.has_onnx), _fmt_val(info_b.has_onnx), ""),
        ("Total Files", _fmt_val(info_a.num_files), _fmt_val(info_b.num_files), ""),
    ]
    _print_table("💾 SIZE & MEMORY", rows, name_a, name_b)

    # ── Tokenizer ─────────────────────────────────────────────
    rows = [
        ("Tokenizer Type", _fmt_val(info_a.tokenizer_type), _fmt_val(info_b.tokenizer_type), ""),
        ("Tokenizer Class", _fmt_val(info_a.tokenizer_class), _fmt_val(info_b.tokenizer_class), ""),
        ("Vocab Size", _fmt_number(info_a.vocab_size), _fmt_number(info_b.vocab_size), ""),
        ("Max Length", _fmt_val(info_a.model_max_length), _fmt_val(info_b.model_max_length), _winner_arrow(info_a.model_max_length, info_b.model_max_length)),
        ("Padding Side", _fmt_val(info_a.padding_side), _fmt_val(info_b.padding_side), ""),
    ]

    # Special tokens comparison
    all_special = set(list(info_a.special_tokens.keys()) + list(info_b.special_tokens.keys()))
    for key in sorted(all_special):
        label = key.replace("_", " ").title()
        va = info_a.special_tokens.get(key, "—")
        vb = info_b.special_tokens.get(key, "—")
        rows.append((label, f"'{va}'" if va != "—" else va, f"'{vb}'" if vb != "—" else vb, ""))

    _print_table("📝 TOKENIZER", rows, name_a, name_b)

    # ── Benchmarks ────────────────────────────────────────────
    all_benchmarks = set(list(info_a.benchmarks.keys()) + list(info_b.benchmarks.keys()))
    if all_benchmarks:
        rows = []
        for key in sorted(all_benchmarks):
            va = info_a.benchmarks.get(key)
            vb = info_b.benchmarks.get(key)
            label = key[:30]  # Truncate long benchmark names
            rows.append((
                label,
                _fmt_val(va),
                _fmt_val(vb),
                _winner_arrow(va, vb, higher_better=True),
            ))
        _print_table("📊 BENCHMARKS", rows, name_a, name_b)
    else:
        print()
        print("  📊 BENCHMARKS")
        print("  No benchmark data found in model cards.")

    # ── Verdict ───────────────────────────────────────────────
    print()
    _print_verdict(info_a, info_b, name_a, name_b)
    print()


def _print_verdict(info_a, info_b, name_a: str, name_b: str) -> None:
    """Print a quick summary verdict."""
    verdicts = []

    # Size comparison
    if info_a.num_parameters and info_b.num_parameters:
        ratio = info_a.num_parameters / info_b.num_parameters
        if ratio > 1.5:
            verdicts.append(f"📏 {name_a} is {ratio:.1f}x larger than {name_b}")
        elif ratio < 0.67:
            verdicts.append(f"📏 {name_b} is {1/ratio:.1f}x larger than {name_a}")
        else:
            verdicts.append(f"📏 Similar size ({_fmt_number(info_a.num_parameters)} vs {_fmt_number(info_b.num_parameters)} params)")

    # Context length
    if info_a.max_position_embeddings and info_b.max_position_embeddings:
        if info_a.max_position_embeddings > info_b.max_position_embeddings:
            verdicts.append(f"📐 {name_a} has longer context ({info_a.max_position_embeddings:,} vs {info_b.max_position_embeddings:,})")
        elif info_b.max_position_embeddings > info_a.max_position_embeddings:
            verdicts.append(f"📐 {name_b} has longer context ({info_b.max_position_embeddings:,} vs {info_a.max_position_embeddings:,})")

    # Popularity
    if info_a.downloads and info_b.downloads:
        if info_a.downloads > info_b.downloads * 2:
            verdicts.append(f"🔥 {name_a} is more popular ({_fmt_number(info_a.downloads)} vs {_fmt_number(info_b.downloads)} downloads)")
        elif info_b.downloads > info_a.downloads * 2:
            verdicts.append(f"🔥 {name_b} is more popular ({_fmt_number(info_b.downloads)} vs {_fmt_number(info_a.downloads)} downloads)")

    # VRAM comparison
    if info_a.estimated_vram_fp16_mb and info_b.estimated_vram_fp16_mb:
        if info_a.estimated_vram_fp16_mb < info_b.estimated_vram_fp16_mb * 0.7:
            verdicts.append(f"⚡ {name_a} needs less VRAM ({_fmt_size(info_a.estimated_vram_fp16_mb)} vs {_fmt_size(info_b.estimated_vram_fp16_mb)} FP16)")
        elif info_b.estimated_vram_fp16_mb < info_a.estimated_vram_fp16_mb * 0.7:
            verdicts.append(f"⚡ {name_b} needs less VRAM ({_fmt_size(info_b.estimated_vram_fp16_mb)} vs {_fmt_size(info_a.estimated_vram_fp16_mb)} FP16)")

    if verdicts:
        print("  ⚡ QUICK VERDICT")
        print("  " + "─" * 50)
        for v in verdicts:
            print(f"  {v}")
    else:
        print("  ⚡ Insufficient data for verdict comparison.")
