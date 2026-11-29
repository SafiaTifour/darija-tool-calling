"""Thin adapter around the pinned official BFCL AST checker.

The checker itself is never reimplemented here.  On the school server the
full `bfcl_eval` package is installed (`pip install -e third_party/gorilla`),
so this module imports the real `ast_checker`.  On a CPU-only machine where a
heavy optional handler dependency (e.g. tree_sitter_java) is missing, we stub
only `bfcl_eval.constants.model_config.MODEL_CONFIG_MAPPING` so the *official*
checker logic can still be exercised in tests.  The stub is recorded in the
returned metadata and must not be used to report paper results.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VENDORED_BFCL = ROOT / "third_party" / "gorilla"
MODEL_KEY = "darija-eval"

_CHECKER: dict[str, Any] | None = None


def _load_checker() -> dict[str, Any]:
    global _CHECKER
    if _CHECKER is not None:
        return _CHECKER

    if str(VENDORED_BFCL) not in sys.path:
        sys.path.insert(0, str(VENDORED_BFCL))

    stub_used = False
    try:
        from bfcl_eval.constants.enums import Language
        from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
        from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    except ImportError:
        # A handler SDK is missing.  Stub only the registry imported by ast_checker.
        for name in list(sys.modules):
            if name == "bfcl_eval.constants.model_config" or name.startswith(
                "bfcl_eval.constants.model_config."
            ):
                del sys.modules[name]
        stub = types.ModuleType("bfcl_eval.constants.model_config")
        stub.MODEL_CONFIG_MAPPING = {}
        sys.modules["bfcl_eval.constants.model_config"] = stub

        from bfcl_eval.constants.enums import Language
        from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

        MODEL_CONFIG_MAPPING = stub.MODEL_CONFIG_MAPPING
        stub_used = True

    # convert_func_name() looks up model_name.replace("_", "/"); keep the key
    # underscore-free so the two forms coincide.  Canonical BFCL names are passed
    # to the checker, so no dot/underscore rewrite is wanted.
    if MODEL_KEY not in MODEL_CONFIG_MAPPING:
        MODEL_CONFIG_MAPPING[MODEL_KEY] = types.SimpleNamespace(underscore_to_dot=False)

    _CHECKER = {
        "ast_checker": ast_checker,
        "Language": Language,
        "stub_used": stub_used,
    }
    return _CHECKER


def checker_metadata() -> dict:
    info = _load_checker()
    return {
        "official_package": "bfcl_eval",
        "bfcl_commit": "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8",
        "local_model_registry_stub": info["stub_used"],
    }


def _flatten_sub_error_types(error: Any) -> list[str]:
    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "sub_error_type" and isinstance(value, str):
                    found.append(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(error)
    return found


def map_taxonomy(result: dict, calls: list[dict], funcs: list[dict]) -> str:
    """Map the official checker's error_type to the handbook §6 taxonomy."""
    if not calls:
        return "no_call_refusal"
    error_type = str(result.get("error_type", ""))
    sub_types = _flatten_sub_error_types(result.get("error"))

    if "wrong_func_name" in error_type or (
        sub_types and all("wrong_func_name" in item for item in sub_types)
    ):
        return "wrong_tool"
    if "wrong_count" in error_type:
        return "call_structure"
    if "missing_required" in error_type or "unexpected_param" in error_type:
        return "missing_or_extra_arg"
    if any("missing_required" in item or "unexpected_param" in item for item in sub_types):
        return "missing_or_extra_arg"
    if any("wrong_func_name" in item for item in sub_types):
        return "wrong_tool"
    if "cannot_find_match" in error_type:
        gold_names = {tool["name"] for tool in funcs}
        if not any(call.get("name") in gold_names for call in calls):
            return "wrong_tool"
        return "wrong_value"
    if "type_error" in error_type or "value_error" in error_type or "unclear" in error_type:
        return "wrong_value"
    return "unclear_evaluator"


def evaluate_calls(
    funcs: list[dict],
    possible_answer: list[dict],
    calls: list[dict],
    bfcl_category: str,
    parse_ok: bool = True,
) -> dict:
    """Run the official AST checker.

    Args:
        funcs: BFCL function docs exactly as in the benchmark.
        possible_answer: BFCL gold `ground_truth` list.
        calls: canonical calls, [{"name": ..., "args": {...}}, ...].
        bfcl_category: simple_python | multiple | parallel | parallel_multiple.
        parse_ok: False when the raw response could not be parsed into calls.
    """
    if not parse_ok:
        return {
            "official_valid": False,
            "official_error": ["model output could not be parsed"],
            "official_error_type": "parse_failure",
            "taxonomy": "format_schema",
        }
    if not calls:
        return {
            "official_valid": False,
            "official_error": [],
            "official_error_type": "no_call",
            "taxonomy": "no_call_refusal",
        }

    info = _load_checker()
    model_output = [{call["name"]: call.get("args") or {}} for call in calls]
    result = info["ast_checker"](
        funcs,
        model_output,
        possible_answer,
        info["Language"].PYTHON,
        bfcl_category,
        MODEL_KEY,
    )
    return {
        "official_valid": bool(result.get("valid", False)),
        "official_error": result.get("error", []),
        "official_error_type": result.get("error_type", ""),
        "taxonomy": "none" if result.get("valid") else map_taxonomy(result, calls, funcs),
    }
