"""BFCL prompt-mode backend (models without native tool calling).

Uses the pinned BFCL system-prompt formatter and AST parser, so the prompt
format is the one the benchmark itself uses.  The frozen argument-value system
prompt is prepended: BFCL's prompt defines the call syntax, ours defines the
argument-language policy applied to every condition and model.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VENDORED_BFCL = ROOT / "third_party" / "gorilla"


class PromptModeUnavailable(RuntimeError):
    pass


def _imports() -> tuple[Any, Any, Any]:
    if str(VENDORED_BFCL) not in sys.path:
        sys.path.insert(0, str(VENDORED_BFCL))
    try:
        from bfcl_eval.constants.default_prompts import DEFAULT_SYSTEM_PROMPT_FORMAT
        from bfcl_eval.constants.enums import Language
        from bfcl_eval.model_handler.utils import (
            default_decode_ast_prompting,
            formulate_system_prompt,
        )
    except Exception as exc:  # tree_sitter_java lives in the model-handler imports
        raise PromptModeUnavailable(
            "BFCL prompt utilities are unavailable "
            f"({exc!r}). Install the full package on the server: "
            "pip install -e third_party/gorilla"
        ) from exc
    return DEFAULT_SYSTEM_PROMPT_FORMAT, formulate_system_prompt, (Language, default_decode_ast_prompting)


def build_prompt(tools: list[dict], extra_system_prompt: str) -> str:
    fmt, formulate, _ = _imports()
    bfcl_prompt = formulate(fmt, tools)
    return extra_system_prompt.strip() + "\n\n" + bfcl_prompt


def parse_output(content: str) -> list[dict]:
    _, _, (language, decode) = _imports()
    decoded = decode(content or "", language.PYTHON, False)
    calls: list[dict] = []
    for entry in decoded:
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ValueError(f"unexpected parsed entry: {entry!r}")
        (name, args), = entry.items()
        calls.append({"name": name, "args": args or {}})
    return calls
