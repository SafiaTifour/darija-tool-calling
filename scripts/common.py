"""Shared helpers for the Darija tool-calling experiment.

Nothing in this file changes model behaviour; it only loads/normalises data and
provides hashing and schema-conversion utilities used by every stage.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml

ROOT = Path(__file__).resolve().parents[1]

CATEGORY_FILES = {
    "simple": "BFCL_v3_simple.json",
    "multiple": "BFCL_v3_multiple.json",
    "parallel": "BFCL_v3_parallel.json",
    "parallel_multiple": "BFCL_v3_parallel_multiple.json",
}

# BFCL v4 renamed "simple" to "simple_python"; the other three are unchanged.
BFCL_CATEGORY = {
    "simple": "simple_python",
    "multiple": "multiple",
    "parallel": "parallel",
    "parallel_multiple": "parallel_multiple",
}

CONDITIONS = ["english", "msa", "darija_ar", "arabizi", "fr_darija"]
NON_ENGLISH = ["msa", "darija_ar", "arabizi", "fr_darija"]
PRIMARY_COMPARISONS = ["msa", "darija_ar", "arabizi", "fr_darija"]

MODEL_DISPLAY = {
    "qwen3-coder-30b-a3b-openrouter": "Qwen3-Coder-30B-A3B",
    "command-r7b-12-2024-openrouter": "Command R7B",
    "mistral-nemo-12b-openrouter": "Mistral NeMo 12B",
    "qwen3-coder-30b-a3b": "Qwen3-Coder-30B-A3B",
    "qwen3-8b": "Qwen3-8B",
    "gemma-3-27b": "Gemma-3-27B",
    "gpt-oss-20b": "GPT-OSS-20B",
    "mistral-small-3-24b": "Mistral Small 3 24B",
}


def display_model(model_id: str) -> str:
    """Short, human-readable model name for tables and figures."""
    return MODEL_DISPLAY.get(model_id, model_id)

TYPE_MAP = {
    "dict": "object",
    "float": "number",
    "tuple": "array",
    "integer": "integer",
    "string": "string",
    "boolean": "boolean",
    "array": "array",
    "number": "number",
    "object": "object",
    "any": None,  # no JSON-Schema type; leave the value free-form
}

ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
LATIN_RE = re.compile(r"[A-Za-z]")
ASCII_DIGITS_RE = re.compile(r"\d+")
ARABIC_INDIC_DIGITS_RE = re.compile(r"[\u0660-\u0669\u06F0-\u06F9]+")
URL_RE = re.compile(r"https?://[^\s<>\"']+")
DATE_RE = re.compile(r"\b\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}\b")
CURRENCY_RE = re.compile(r"(?:[$€£¥₹]|USD|EUR|GBP|DZD|MAD|TND)\s?\d(?:[\d,]*\d)?(?:\.\d+)?|\d(?:[\d,]*\d)?(?:\.\d+)?\s?(?:USD|EUR|GBP|DZD|MAD|TND|dollars?|euros?)", re.I)
CODE_INLINE_RE = re.compile(r"`([^`]{1,120})`")
CODE_BLOCK_RE = re.compile(r"```[\s\S]{0,2000}?```")
IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b|\b[A-Z]{2,}[0-9]+[A-Z]*\b|\b[0-9]+[A-Z]{2,}\b")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: str | Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_yaml(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def flatten_question(question: Any) -> str:
    """Flatten a BFCL question (list of turns of message dicts) to one user string."""
    if isinstance(question, str):
        return question
    parts: list[str] = []
    if isinstance(question, list):
        for turn in question:
            messages = turn if isinstance(turn, list) else [turn]
            for msg in messages:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    parts.append(str(msg.get("content", "")))
    return "\n".join(p for p in parts if p)


def load_source(data_dir: str | Path | None = None) -> dict[str, dict]:
    """Load the pinned BFCL single-turn AST items and join gold answers by id."""
    data_dir = Path(data_dir) if data_dir else ROOT / "data" / "source"
    source: dict[str, dict] = {}
    for category, filename in CATEGORY_FILES.items():
        question_path = data_dir / filename
        gold_path = data_dir / "gold" / filename
        gold = {row["id"]: row["ground_truth"] for row in read_jsonl(gold_path)}
        for row in read_jsonl(question_path):
            base_id = row["id"]
            if base_id in source:
                raise ValueError(f"duplicate base id {base_id}")
            if base_id not in gold:
                raise ValueError(f"missing gold for {base_id}")
            source[base_id] = {
                "base_id": base_id,
                "source_category": category,
                "bfcl_category": BFCL_CATEGORY[category],
                "question": flatten_question(row["question"]),
                "tools": row["function"],
                "original_gold": gold[base_id],
            }
    return source


def load_pilot_ids(path: str | Path | None = None) -> list[str]:
    path = Path(path) if path else ROOT / "data" / "manifests" / "pilot_base_ids.txt"
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_aligned(path: str | Path | None = None) -> list[dict]:
    path = Path(path) if path else ROOT / "data" / "validated" / "aligned_final.jsonl"
    return read_jsonl(path)


def num_required_args(tools: list[dict]) -> int:
    total = 0
    for tool in tools:
        params = tool.get("parameters") or {}
        total += len(params.get("required") or [])
    return total


def sanitize_name(name: str) -> str:
    """OpenAI function names must match ^[a-zA-Z0-9_-]{1,64}$."""
    clean = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
    return clean[:64]


def build_name_map(tools: list[dict]) -> dict[str, str]:
    """Map API-safe names back to the canonical BFCL names (which may contain dots)."""
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for tool in tools:
        canonical = tool["name"]
        api = sanitize_name(canonical)
        if api in used and mapping.get(api) != canonical:
            # Extremely unlikely (two BFCL names differing only in punctuation).
            suffix = 2
            while f"{api[:60]}_{suffix}" in used:
                suffix += 1
            api = f"{api[:60]}_{suffix}"
        used.add(api)
        mapping[api] = canonical
    return mapping


def _convert_schema(node: Any) -> Any:
    if isinstance(node, dict):
        out: dict = {}
        for key, value in node.items():
            if key == "type" and isinstance(value, str):
                mapped = TYPE_MAP.get(value, value)
                if mapped is None:
                    continue
                out[key] = mapped
            else:
                out[key] = _convert_schema(value)
        return out
    if isinstance(node, list):
        return [_convert_schema(item) for item in node]
    return node


def to_openai_tools(tools: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """Convert BFCL function docs to OpenAI tool specs; return (tools, sanitized->canonical)."""
    name_map = build_name_map(tools)
    canonical_to_api = {v: k for k, v in name_map.items()}
    specs = []
    for tool in tools:
        params = _convert_schema(tool.get("parameters") or {"type": "object", "properties": {}})
        if not isinstance(params, dict):
            params = {"type": "object", "properties": {}}
        params.setdefault("type", "object")
        params.setdefault("properties", {})
        params.setdefault("required", [])
        specs.append(
            {
                "type": "function",
                "function": {
                    "name": canonical_to_api[tool["name"]],
                    "description": tool.get("description", ""),
                    "parameters": params,
                },
            }
        )
    return specs, name_map


def canonical_calls(raw_calls: list[dict], name_map: dict[str, str]) -> list[dict]:
    """Convert API-safe tool calls to canonical BFCL names.

    raw_calls: [{"name": <api name>, "args": {...}}]
    """
    out = []
    for call in raw_calls:
        name = str(call.get("name", ""))
        out.append({"name": name_map.get(name, name), "args": call.get("args") or {}})
    return out


def has_arabic(text: str) -> bool:
    return bool(ARABIC_RE.search(text or ""))


def strip_arabic_diacritics(text: str) -> str:
    return re.sub(r"[\u064B-\u065F\u0670]", "", text)


def normalize_string(value: str) -> str:
    """BFCL-like string normalisation used only for diagnostics, not for scoring."""
    text = unicodedata.normalize("NFKC", value or "")
    text = strip_arabic_diacritics(text)
    text = re.sub(r"[ ,./\-_*^]", "", text)
    return text.lower().replace("'", '"')


def digit_sequences(text: str) -> list[str]:
    """Raw ASCII digit runs (kept for diagnostics that explicitly want them)."""
    return ASCII_DIGITS_RE.findall(text or "")


_ORDINAL_OR_UNIT = re.compile(
    r"(?:st|nd|rd|th|d|er|re|e|ème|eme|ère|ere|%|am|pm|kg|km|cm|mm|gb|mb|tb)(?![A-Za-z])",
    re.I,
)


def numeric_tokens(text: str) -> list[str]:
    """Numeric tokens, ignoring Arabizi digit-letters embedded in Latin words.

    In Arabizi, 2/3/5/7/8/9 stand for Arabic letters (e.g. ``ta3``, ``9ar3at``,
    ``7jezli``).  A digit glued to a Latin letter is therefore not a quantity and
    must not enter the digit-multiset corruption check.  Digits inside known
    identifiers (``CA123456``, ``BRCA1``) are covered by the protected-span check.
    """
    out: list[str] = []
    for match in re.finditer(r"\d[\d,]*(?:\.\d+)?", text or ""):
        start, end = match.span()
        previous = text[start - 1] if start > 0 else ""
        following = text[end : end + 3]
        if previous.isascii() and previous.isalpha():
            continue
        if following[:1].isascii() and following[:1].isalpha():
            if not _ORDINAL_OR_UNIT.match(following):
                continue
        out.append(match.group(0).rstrip(","))
    return out


def arabic_indic_digits(text: str) -> list[str]:
    return ARABIC_INDIC_DIGITS_RE.findall(text or "")


def contains_code(text: str) -> bool:
    return bool(CODE_BLOCK_RE.search(text or "") or CODE_INLINE_RE.search(text or ""))


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def fmt_float(value: float, digits: int = 3) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float) and value != value:
        return "NA"
    return f"{value:.{digits}f}"
