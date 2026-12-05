#!/usr/bin/env python3
"""Figures for the paper, drawn only from analysis/main_results.json.

    python scripts/21_figures.py

Writes analysis/figures/*.png|pdf plus analysis/figures/CAPTIONS.md and
figures.json.  Missing inputs produce a warning and skip that figure; no
placeholder numbers are invented.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import CONDITIONS, ROOT, display_model, read_json, write_json  # noqa: E402

TAXONOMY_ORDER = [
    "no_call_refusal",
    "format_schema",
    "wrong_tool",
    "missing_or_extra_arg",
    "wrong_value",
    "call_structure",
    "unclear_evaluator",
]


def _run_sort_key(run_id: str) -> tuple[str, int]:
    for suffix, rank in (("_english_normalize", 1), ("_normalize", 0)):
        if run_id.endswith(suffix):
            return run_id[: -len(suffix)], rank
    return run_id, 0


def load_results(path: Path) -> dict:
    results = read_json(path)
    if not results:
        raise SystemExit("missing {}; run scripts/20_analyze.py first".format(path))
    return results


def model_blocks(results: dict, mode: str) -> dict:
    out = {}
    for model_id, modes in (results.get("models") or {}).items():
        block = modes.get(mode)
        if isinstance(block, dict) and "condition_stats" in block:
            out[model_id] = block
    return out


def accuracy_matrix(results: dict, mode: str):
    import numpy as np

    blocks = model_blocks(results, mode)
    models = sorted(blocks)
    conditions = [condition for condition in CONDITIONS if any(condition in blocks[m]["condition_stats"] for m in models)]
    matrix = np.full((len(models), len(conditions)), np.nan)
    for row, model_id in enumerate(models):
        for column, condition in enumerate(conditions):
            stats = blocks[model_id]["condition_stats"].get(condition)
            if stats and stats.get("n_ok"):
                matrix[row, column] = stats["accuracy"]
    return models, conditions, matrix


def fig_accuracy_heatmap(results: dict, out_dir: Path, formats: list[str], dpi: int) -> dict | None:
    import matplotlib.pyplot as plt
    import numpy as np

    models, conditions, matrix = accuracy_matrix(results, "direct")
    if not models or not conditions:
        return None
    fig, ax = plt.subplots(figsize=(1.2 * len(conditions) + 3.0, 0.55 * len(models) + 1.8))
    image = ax.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(conditions, rotation=25, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([display_model(model) for model in models])
    for row in range(len(models)):
        for column in range(len(conditions)):
            value = matrix[row, column]
            if not math.isnan(value):
                ax.text(
                    column,
                    row,
                    "{:.1f}".format(100 * value),
                    ha="center",
                    va="center",
                    color="white" if value < 0.6 else "black",
                    fontsize=9,
                )
    ax.set_title("Direct-call accuracy (%) by condition")
    bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    bar.ax.yaxis.set_major_formatter("{x:.0%}")
    fig.tight_layout()
    return save(fig, out_dir, "fig_accuracy_heatmap", formats, dpi)


def fig_forest(results: dict, out_dir: Path, formats: list[str], dpi: int) -> dict | None:
    import matplotlib.pyplot as plt

    entries = results.get("primary_comparisons") or []
    if not entries:
        return None
    labels = []
    for entry in entries:
        labels.append("{} · {} · {}".format(display_model(entry["model_id"]), entry["mode"], entry["variant"]))
    fig_height = max(2.5, 0.28 * len(entries) + 1.5)
    fig, ax = plt.subplots(figsize=(7.5, fig_height))
    positions = list(range(len(entries)))[::-1]
    for position, entry in zip(positions, entries):
        low = entry["ci_low"] * 100
        high = entry["ci_high"] * 100
        diff = entry["diff"] * 100
        color = "#1b7837" if entry.get("significant") else "#777777"
        ax.errorbar(
            diff,
            position,
            xerr=[[diff - low], [high - diff]],
            fmt="o",
            color=color,
            ecolor=color,
            capsize=3,
            markersize=5,
        )
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Paired accuracy difference vs English, percentage points (variant minus English)")
    ax.set_title("English vs each variant (95% bootstrap CI, Holm-significant in green)")
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    fig.tight_layout()
    return save(fig, out_dir, "fig_forest_primary", formats, dpi)


def fig_normalize_effect(results: dict, out_dir: Path, formats: list[str], dpi: int) -> dict | None:
    import matplotlib.pyplot as plt
    import numpy as np

    direct = model_blocks(results, "direct")
    normalize = model_blocks(results, "normalize")
    models = sorted(set(direct) & set(normalize))
    if not models:
        return None
    conditions = [condition for condition in CONDITIONS if any(condition in direct[m]["condition_stats"] for m in models)]
    columns = 2 if len(models) > 1 else 1
    rows = int(math.ceil(len(models) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 3.2 * rows), squeeze=False)
    width = 0.38
    x = np.arange(len(conditions))
    for index, model_id in enumerate(models):
        axis = axes[index // columns][index % columns]
        direct_values = [
            100 * (direct[model_id]["condition_stats"].get(condition) or {}).get("accuracy", float("nan"))
            for condition in conditions
        ]
        normalize_values = [
            100 * (normalize[model_id]["condition_stats"].get(condition) or {}).get("accuracy", float("nan"))
            for condition in conditions
        ]
        axis.bar(x - width / 2, [0 if math.isnan(v) else v for v in direct_values], width, label="direct")
        axis.bar(x + width / 2, [0 if math.isnan(v) else v for v in normalize_values], width, label="normalize")
        axis.set_xticks(x)
        axis.set_xticklabels(conditions, rotation=25, ha="right", fontsize=8)
        axis.set_ylim(0, 100)
        axis.set_ylabel("Accuracy (%)")
        axis.set_title(display_model(model_id), fontsize=9)
        axis.grid(axis="y", color="#dddddd", linewidth=0.6)
        if index == 0:
            axis.legend(fontsize=8)
    for index in range(len(models), rows * columns):
        axes[index // columns][index % columns].axis("off")
    fig.suptitle("Direct vs normalize-then-call accuracy", y=1.0)
    fig.tight_layout()
    return save(fig, out_dir, "fig_normalize_effect", formats, dpi)


def fig_taxonomy(results: dict, out_dir: Path, formats: list[str], dpi: int) -> dict | None:
    import matplotlib.pyplot as plt
    import numpy as np

    counts = (results.get("error_taxonomy") or {}).get("counts") or []
    rows = [row for row in counts if row.get("mode") == "direct"]
    if not rows:
        return None
    by_condition: dict[str, dict[str, int]] = {}
    for row in rows:
        by_condition.setdefault(row["condition"], {})
        by_condition[row["condition"]][row["taxonomy"]] = (
            by_condition[row["condition"]].get(row["taxonomy"], 0) + row["count"]
        )
    conditions = [condition for condition in CONDITIONS if condition in by_condition]
    taxonomy = [name for name in TAXONOMY_ORDER if any(name in by_condition[c] for c in conditions)]
    fig, ax = plt.subplots(figsize=(1.6 * len(conditions) + 2.5, 4.2))
    bottom = np.zeros(len(conditions))
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(taxonomy))))
    for color, name in zip(colors, taxonomy):
        values = []
        for condition in conditions:
            total = sum(by_condition[condition].values())
            values.append(by_condition[condition].get(name, 0) / total if total else 0.0)
        ax.bar(conditions, values, bottom=bottom, label=name, color=color)
        bottom += np.array(values)
    ax.set_ylabel("Share of direct-call outcomes")
    ax.set_ylim(0, 1.0)
    ax.set_title("Official-checker error taxonomy (direct mode, all models)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    fig.tight_layout()
    return save(fig, out_dir, "fig_error_taxonomy", formats, dpi)


def fig_english_control(results: dict, out_dir: Path, formats: list[str], dpi: int) -> dict | None:
    import matplotlib.pyplot as plt
    import numpy as np

    entries = results.get("english_control") or []
    entries = [entry for entry in entries if entry.get("vs_direct")]
    if not entries:
        return None
    fig, ax = plt.subplots(figsize=(1.6 * len(entries) + 2.0, 3.6))
    x = np.arange(len(entries))
    width = 0.36
    direct_values = [entry["vs_direct"]["accuracy_first"] for entry in entries]
    normalized_values = [entry["vs_direct"]["accuracy_second"] for entry in entries]
    ax.bar(x - width / 2, direct_values, width, label="direct English")
    ax.bar(x + width / 2, normalized_values, width, label="normalised English")
    for position, entry in zip(x, entries):
        ax.text(
            position,
            max(direct_values[position], normalized_values[position]) + 0.02,
            "n={}".format(entry["vs_direct"]["n"]),
            ha="center",
            fontsize=8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([display_model(entry["model_id"]) for entry in entries], rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy")
    ax.set_title("English normalisation control")
    ax.legend(fontsize=8)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    fig.tight_layout()
    return save(fig, out_dir, "fig_english_control", formats, dpi)


def fig_sensitivity(results: dict, out_dir: Path, formats: list[str], dpi: int) -> dict | None:
    import matplotlib.pyplot as plt

    rows = ((results.get("sensitivity") or {}).get("by_source_category") or {}).get("comparisons") or []
    if not rows:
        return None
    models = sorted({row["model_id"] for row in rows})
    variants = [variant for variant in ["msa", "darija_ar", "arabizi", "fr_darija"] if any(row["variant"] == variant for row in rows)]
    strata = sorted({row["stratum"] for row in rows})
    fig, axes = plt.subplots(len(models), 1, figsize=(6.4, 2.6 * len(models)), squeeze=False)
    for index, model_id in enumerate(models):
        axis = axes[index][0]
        for variant in variants:
            values = []
            for stratum in strata:
                match = [
                    row
                    for row in rows
                    if row["model_id"] == model_id and row["stratum"] == stratum and row["variant"] == variant
                ]
                values.append(100 * match[0]["diff"] if match else float("nan"))
            axis.plot(strata, values, marker="o", label=variant)
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_title(display_model(model_id), fontsize=9)
        axis.set_ylabel("difference vs English (pp)")
        axis.grid(axis="y", color="#dddddd", linewidth=0.6)
        if index == 0:
            axis.legend(fontsize=7)
    axes[-1][0].tick_params(axis="x", labelrotation=20)
    fig.suptitle("Paired difference by source category (direct mode)", y=1.0)
    fig.tight_layout()
    return save(fig, out_dir, "fig_sensitivity_category", formats, dpi)


def fig_corruption(results: dict, out_dir: Path, formats: list[str], dpi: int) -> dict | None:
    import matplotlib.pyplot as plt
    import numpy as np

    audit = read_json(out_dir.parent / "normalization_audit.json")
    if not audit or not audit.get("runs"):
        return None
    labels = []
    values = []
    for run_id in sorted(audit["runs"], key=_run_sort_key):
        block = audit["runs"][run_id]
        if run_id.endswith("_english_normalize"):
            name = display_model(run_id[: -len("_english_normalize")]) + " (control)"
        elif run_id.endswith("_normalize"):
            name = display_model(run_id[: -len("_normalize")])
        else:
            name = display_model(run_id)
        by_condition = block.get("by_condition") or {}
        for condition in [condition for condition in CONDITIONS if condition in by_condition]:
            labels.append("{}\n{}".format(name, condition))
            values.append(100 * by_condition[condition].get("rate", 0.0))
    if not labels:
        return None
    fig, ax = plt.subplots(figsize=(max(5.0, 0.45 * len(labels) + 2.0), 3.6))
    ax.bar(range(len(labels)), values, color="#b2182b")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("Flagged rows (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Normalizer-induced argument corruption")
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    fig.tight_layout()
    return save(fig, out_dir, "fig_normalization_corruption", formats, dpi)


def save(fig, out_dir: Path, stem: str, formats: list[str], dpi: int) -> dict:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in formats:
        path = out_dir / "{}.{}".format(stem, extension)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        try:
            shown = path.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            shown = str(path)
        paths.append(shown)
    plt.close(fig)
    return {"stem": stem, "paths": paths}


CAPTIONS = {
    "fig_accuracy_heatmap": "Direct-call accuracy by model and condition. Cells are percentages over ok rows; the English column is the reference.",
    "fig_forest_primary": "Paired accuracy difference between each variant and English with 95% category-stratified bootstrap intervals. Green marks comparisons that survive Holm correction within the model/mode family.",
    "fig_normalize_effect": "Direct versus normalize-then-call accuracy per model and condition.",
    "fig_error_taxonomy": "Distribution of official-checker outcomes in direct mode, pooled over models, within each condition.",
    "fig_english_control": "Accuracy on the fixed 200-item English control set when called directly and when passed through the same normalizer.",
    "fig_sensitivity_category": "Paired variant-minus-English accuracy difference by BFCL source category (direct mode), exploratory.",
    "fig_normalization_corruption": "Share of normalize rows with at least one of the eleven audit flags.",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=str(ROOT / "analysis/main_results.json"))
    parser.add_argument("--out-dir", default=str(ROOT / "analysis/figures"))
    parser.add_argument("--formats", default="png,pdf")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args(argv)

    try:
        import matplotlib
    except ImportError as exc:
        raise SystemExit("matplotlib is required for figures: {}".format(exc))

    matplotlib.use("Agg")
    results = load_results(Path(args.results))
    out_dir = Path(args.out_dir)
    formats = [part.strip() for part in args.formats.split(",") if part.strip()]

    generated = []
    for builder in (
        fig_accuracy_heatmap,
        fig_forest,
        fig_normalize_effect,
        fig_taxonomy,
        fig_english_control,
        fig_sensitivity,
        fig_corruption,
    ):
        try:
            entry = builder(results, out_dir, formats, args.dpi)
        except Exception as exc:  # one broken panel must not hide the others
            print("!! {} failed: {!r}".format(builder.__name__, exc))
            continue
        if entry:
            generated.append(entry)
            print("wrote {}".format(", ".join(entry["paths"])))

    if not generated:
        print("!! no figures generated (empty analysis?)")
        return 1

    captions = {entry["stem"]: CAPTIONS.get(entry["stem"], "") for entry in generated}
    lines = ["# Figure captions", "", "Generated by `scripts/21_figures.py`.", ""]
    for entry in generated:
        lines += ["## {}".format(entry["stem"]), "", captions[entry["stem"]], "", "Files: " + ", ".join(entry["paths"]), ""]
    (out_dir / "CAPTIONS.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(out_dir / "figures.json", {"figures": generated, "captions": captions})
    print("wrote {} figures".format(len(generated)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
