#!/usr/bin/env python3
"""Run one model in one mode over the aligned dataset.

Examples (school server, vLLM already serving):
    python scripts/run_eval.py --config configs/models/qwen3_coder_30b_a3b.yaml \
        --data data/validated/aligned_final.jsonl --mode direct \
        --base-url http://127.0.0.1:8000/v1
    python scripts/run_eval.py ... --mode normalize
    python scripts/run_eval.py ... --mode normalize --conditions english \
        --base-ids-file data/validated/english_control_ids.txt

Every row stores the exact prompt text, raw response, canonical parsed calls,
official-checker verdict, token counts, latency and failure status.  Reruns
resume by (base_id, condition) and refuse to mix fingerprints.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

from common import (  # noqa: E402
    CONDITIONS,
    ROOT,
    build_name_map,
    canonical_calls,
    load_source,
    load_yaml,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    to_openai_tools,
    utc_now,
    write_json,
)
from llm_client import ApiError, ChatClient  # noqa: E402
from official_checker import checker_metadata, evaluate_calls  # noqa: E402

MAX_REQUEST_ERROR_SHARE = 0.05
MIN_ROWS_BEFORE_ABORT_CHECK = 20


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="configs/models/<model>.yaml")
    parser.add_argument(
        "--data", default=str(ROOT / "data/validated/aligned_final.jsonl")
    )
    parser.add_argument("--mode", choices=["direct", "normalize"], required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument(
        "--api-key",
        default=None,
        help="bearer token; defaults to $BFCL_API_KEY so it never enters argv or the run log",
    )
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--base-ids-file", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--system-prompt-file", default=str(ROOT / "prompts/system_prompt_v1.txt"))
    parser.add_argument(
        "--normalizer-prompt-file", default=str(ROOT / "prompts/normalizer_prompt_v1.txt")
    )
    parser.add_argument("--retry-on-invalid", action="store_true")
    parser.add_argument("--allow-unfrozen", action="store_true")
    parser.add_argument(
        "--allow-unfrozen-model",
        action="store_true",
        help="accept a model absent from FREEZE.json (API-served, provider-managed "
        "weights); dataset and prompt hashes stay enforced",
    )
    parser.add_argument("--freeze", default=str(ROOT / "data/validated/FREEZE.json"))
    parser.add_argument(
        "--provisional",
        action="store_true",
        help="accept a provisional (pre-audit) freeze; rows are marked provisional",
    )
    parser.add_argument("--skip-model-check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-id", default=None)
    return parser.parse_args(argv)


def resolve_api_key(cli_value: str | None = None) -> str:
    """Bearer token for the endpoint. `BFCL_API_KEY` keeps it out of argv and run logs."""
    return cli_value or os.environ.get("BFCL_API_KEY") or "EMPTY"


def strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_arguments(raw: Any) -> tuple[dict, bool, str | None]:
    """Return (args, parse_ok, repair_note)."""
    if isinstance(raw, dict):
        return raw, True, None
    if raw in (None, ""):
        return {}, True, None
    if not isinstance(raw, str):
        return {}, False, f"unexpected argument type {type(raw).__name__}"
    text = strip_fences(raw)
    try:
        value = json.loads(text)
        return (value, True, None) if isinstance(value, dict) else ({}, False, "arguments are not a JSON object")
    except json.JSONDecodeError:
        pass
    try:
        value = ast.literal_eval(text)
        if isinstance(value, dict):
            return value, True, "literal_eval"
    except (ValueError, SyntaxError):
        pass
    return {}, False, "invalid JSON arguments"


QWEN3_XML_CALL = re.compile(
    r"<tool_call>\s*<function=([^<>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S
)
QWEN3_XML_PARAM = re.compile(r"<parameter=([^<>\s]+)>\s*(.*?)\s*</parameter>", re.S)


def xml_parameter(text: str) -> Any:
    """vLLM's qwen3_xml parser decodes JSON literals and keeps other text as a string."""
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return text.strip()


def parse_qwen3_xml(content: str, name_map: dict[str, str]) -> list[dict]:
    calls = []
    for name, body in QWEN3_XML_CALL.findall(content or ""):
        args = {key: xml_parameter(value) for key, value in QWEN3_XML_PARAM.findall(body)}
        calls.append({"name": name_map.get(name, name), "args": args})
    return calls


def parse_native(
    message: dict, name_map: dict[str, str], fallback: str | None = None
) -> tuple[list[dict], bool, str | None, str]:
    calls: list[dict] = []
    parse_ok = True
    repair: str | None = None
    for entry in message.get("tool_calls") or []:
        function = entry.get("function") or {}
        name = function.get("name")
        if not name:
            parse_ok = False
            continue
        args, ok, note = parse_arguments(function.get("arguments"))
        if not ok:
            parse_ok = False
        repair = repair or note
        calls.append({"name": name_map.get(name, name), "args": args})
    channel = "native"
    if not calls and fallback == "qwen3_xml":
        # A vLLM server without --tool-call-parser qwen3_xml returns the
        # template's XML tool syntax as plain content.
        calls = parse_qwen3_xml(message.get("content") or "", name_map)
        if calls:
            channel = "qwen3_xml"
    return calls, parse_ok, repair, channel


def normalizer_status(original: str, normalized: str) -> str:
    if not normalized.strip():
        return "empty"
    if normalized.strip() == original.strip():
        return "unchanged"
    ratio = len(normalized.split()) / max(1, len(original.split()))
    if ratio > 3.0:
        return "verbose"
    return "ok"


def fingerprint(payload: dict) -> str:
    return sha256_text(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def check_freeze(
    freeze_path: Path,
    data_path: Path,
    prompt_paths: list[Path],
    require: bool,
    model_cfg: dict | None = None,
    model_cfg_path: Path | None = None,
    provisional: bool = False,
    allow_unfrozen_model: bool = False,
) -> dict:
    if not require:
        print("!! WARNING: running WITHOUT a verified frozen dataset. Never report these rows as results.")
        return {}
    if not freeze_path.exists():
        raise SystemExit(
            "No frozen dataset found ({}). Run scripts/10_freeze.py first, "
            "or pass --allow-unfrozen for a smoke test.".format(freeze_path)
        )
    freeze = read_json(freeze_path)
    if freeze.get("synthetic"):
        raise SystemExit("{} is synthetic; it can only be used with --allow-unfrozen.".format(freeze_path))
    if freeze.get("provisional") and not provisional:
        raise SystemExit(
            "{} is a provisional freeze without a human audit; rerun with --provisional "
            "so the run is marked provisional.".format(freeze_path)
        )
    if provisional and not freeze.get("provisional"):
        raise SystemExit(
            "--provisional was given but {} is a canonical freeze; drop the flag.".format(freeze_path)
        )
    expected = {entry["path"]: entry["sha256"] for entry in freeze.get("files", [])}
    for path in [data_path, *prompt_paths]:
        try:
            rel = path.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            rel = path.resolve().as_posix()
        if rel not in expected:
            raise SystemExit(f"{rel} is not covered by FREEZE.json; re-freeze before running.")
        actual = sha256_file(path)
        if actual != expected[rel]:
            raise SystemExit(
                f"{rel} changed since freeze (expected {expected[rel][:12]}, got {actual[:12]})."
            )
    if model_cfg and model_cfg_path:
        registered = (freeze.get("models") or {}).get(model_cfg["id"])
        if not registered:
            if not allow_unfrozen_model:
                raise SystemExit(
                    f"model {model_cfg['id']} is not in FREEZE.json; re-freeze, or pass "
                    "--allow-unfrozen-model for an API-served model"
                )
            print(
                "!! WARNING: model {} is not in FREEZE.json (API-served weights, "
                "provider-managed revision). Dataset and prompts are still verified; "
                "record this deviation in LOG.md.".format(model_cfg["id"])
            )
            return freeze
        if registered.get("config_sha256") != sha256_file(model_cfg_path):
            raise SystemExit(
                f"{model_cfg_path} changed since freeze; re-freeze before running."
            )
        if not freeze.get("provisional") and str(registered.get("revision") or "").strip() in ("", "main"):
            raise SystemExit("FREEZE.json holds a mutable model revision; re-freeze after pinning.")
        if registered.get("model_repo") != model_cfg.get("model_repo") or registered.get(
            "revision"
        ) != model_cfg.get("revision"):
            raise SystemExit("model repo/revision differs from FREEZE.json; re-freeze.")
    return freeze


def load_rows(
    data_path: Path,
    conditions: set[str],
    base_ids: set[str] | None,
    source: dict[str, dict],
) -> list[dict]:
    rows = read_jsonl(data_path)
    seen: set[tuple[str, str]] = set()
    out = []
    for row in rows:
        condition = row.get("condition")
        if condition not in conditions:
            continue
        base_id = row.get("base_id")
        if base_id not in source:
            raise SystemExit(f"{base_id}: not found in pinned BFCL source")
        if base_ids is not None and base_id not in base_ids:
            continue
        key = (base_id, condition)
        if key in seen:
            raise SystemExit(f"duplicate row for {key} in {data_path}")
        seen.add(key)
        text = (row.get("user_text") or "").strip()
        if not text:
            raise SystemExit(f"{key}: empty user_text")
        # Three BFCL questions end with a space; the aligned file stores the
        # stripped text, so only surrounding whitespace may differ.
        if condition == "english" and text != source[base_id]["question"].strip():
            raise SystemExit(
                f"{base_id}: English text differs from the pinned BFCL question; "
                "the English condition must stay verbatim."
            )
        out.append({**row, "source_category": source[base_id]["source_category"]})
    out.sort(key=lambda row: (row["base_id"], CONDITIONS.index(row["condition"])))
    return out


def make_row_skeleton(
    item: dict,
    cfg: dict,
    args: argparse.Namespace,
    run_fp: str,
    frozen: bool,
) -> dict:
    return {
        "run_id": args.run_id,
        "model_id": cfg["id"],
        "model_repo": cfg["model_repo"],
        "model_revision": cfg.get("revision"),
        "served_model_name": cfg["served_model_name"],
        "tool_mode": cfg.get("mode", "native"),
        "mode": args.mode,
        "retry_on_invalid": bool(args.retry_on_invalid),
        "base_id": item["base_id"],
        "condition": item["condition"],
        "source_category": item["source_category"],
        "bfcl_category": item["bfcl_category"],
        "user_text": item["user_text"],
        "english_text": item.get("english_text") or item["user_text"],
        "normalized_text": None,
        "prompt_text": None,
        "raw_response": None,
        "parsed_calls": [],
        "correct": None,
        "taxonomy": None,
        "official_valid": None,
        "official_error": None,
        "official_error_type": None,
        "parse_ok": None,
        "parse_repair": None,
        "finish_reason": None,
        "truncated": False,
        "failure_status": "ok",
        "error": None,
        "normalizer_status": None,
        "normalizer_input_tokens": 0,
        "normalizer_output_tokens": 0,
        "normalizer_latency": 0.0,
        "normalizer_finish_reason": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "latency": 0.0,
        "attempts": [],
        "fingerprint": run_fp,
        "frozen_dataset": frozen,
        "provisional": bool(getattr(args, "provisional", False)),
        "timestamp": utc_now(),
    }


def call_model(
    client: ChatClient,
    cfg: dict,
    item: dict,
    messages: list[dict],
    tools_spec: list[dict] | None,
    max_tokens: int,
) -> tuple[dict, list[dict], bool, str | None, str]:
    response = client.chat(
        messages,
        tools=tools_spec if cfg.get("mode", "native") == "native" else None,
        max_tokens=max_tokens,
        extra_body=cfg.get("extra_body"),
    )
    if cfg.get("mode", "native") == "native":
        calls, parse_ok, repair, channel = parse_native(
            response["message"],
            item["_name_map"],
            fallback=cfg.get("response_tool_parser"),
        )
    else:
        import prompt_mode

        try:
            calls = prompt_mode.parse_output(response["content"] or "")
            parse_ok, repair = True, None
        except Exception:
            calls, parse_ok, repair = [], False, "prompt_mode_parse"
        calls = canonical_calls(calls, item["_name_map"])
        channel = "prompt"
    return response, calls, parse_ok, repair, channel


def evaluate(item: dict, calls: list[dict], parse_ok: bool) -> dict:
    return evaluate_calls(
        item["tools"],
        item["original_gold"],
        calls,
        item["bfcl_category"],
        parse_ok=parse_ok,
    )


def attempt_record(
    response: dict, calls: list[dict], parse_ok: bool, verdict: dict, channel: str
) -> dict:
    return {
        "raw_content": response.get("content"),
        "finish_reason": response.get("finish_reason"),
        "parsed_calls": calls,
        "parse_ok": parse_ok,
        "parse_channel": channel,
        "official_valid": verdict["official_valid"],
        "official_error": verdict["official_error"],
        "taxonomy": verdict["taxonomy"],
        "input_tokens": response["usage"]["prompt_tokens"],
        "output_tokens": response["usage"]["completion_tokens"],
    }


def retry_error_text(verdict: dict, calls: list[dict]) -> str:
    errors = verdict.get("official_error") or []
    if isinstance(errors, list) and errors:
        parts = []
        for entry in errors[:3]:
            parts.append(entry if isinstance(entry, str) else json.dumps(entry, ensure_ascii=False))
        return "\n".join(parts)[:1500]
    if not calls:
        return "No tool call was produced."
    return "The tool calls did not match the tool interface."


def process_item(
    item: dict,
    cfg: dict,
    args: argparse.Namespace,
    client: ChatClient,
    run_fp: str,
    frozen: bool,
    system_prompt: str,
    normalizer_template: str,
    retry_template: str,
    tools_spec: list[dict],
    decoding: dict,
) -> dict:
    row = make_row_skeleton(item, cfg, args, run_fp, frozen)
    if cfg.get("mode", "native") == "prompt":
        import prompt_mode

        system_content = prompt_mode.build_prompt(item["tools"], system_prompt)
    else:
        system_content = system_prompt
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": item["user_text"]},
    ]
    try:
        if args.mode == "normalize":
            norm_response = client.chat(
                [{"role": "user", "content": normalizer_template.replace("{text}", item["user_text"])}],
                tools=None,
                max_tokens=int(decoding["normalizer_max_tokens"]),
                extra_body=cfg.get("extra_body"),
            )
            normalized = (norm_response["content"] or "").strip()
            row["normalized_text"] = normalized
            row["normalizer_status"] = normalizer_status(item["user_text"], normalized)
            row["normalizer_input_tokens"] = norm_response["usage"]["prompt_tokens"]
            row["normalizer_output_tokens"] = norm_response["usage"]["completion_tokens"]
            row["normalizer_latency"] = norm_response["latency"]
            row["normalizer_finish_reason"] = norm_response.get("finish_reason")
            messages[1]["content"] = normalized
        row["prompt_text"] = messages[1]["content"]

        max_tokens = int(cfg.get("max_tokens") or decoding["max_tokens"])
        response, calls, parse_ok, repair, channel = call_model(
            client, cfg, item, messages, tools_spec, max_tokens
        )
        verdict = evaluate(item, calls, parse_ok)
        row["attempts"].append(attempt_record(response, calls, parse_ok, verdict, channel))

        if args.retry_on_invalid and not verdict["official_valid"]:
            retry_prompt = retry_error_text(verdict, calls)
            retry_messages = messages + [
                {
                    "role": "user",
                    "content": retry_template.replace("{error}", retry_prompt),
                }
            ]
            response2, calls2, parse_ok2, repair2, channel2 = call_model(
                client, cfg, item, retry_messages, tools_spec, max_tokens
            )
            verdict2 = evaluate(item, calls2, parse_ok2)
            row["attempts"].append(attempt_record(response2, calls2, parse_ok2, verdict2, channel2))
            response, calls, parse_ok, repair, channel, verdict = (
                response2,
                calls2,
                parse_ok2,
                repair2,
                channel2,
                verdict2,
            )

        row.update(
            {
                "raw_response": {
                    "content": response.get("content"),
                    "reasoning_content": response.get("reasoning_content"),
                    "tool_calls": response.get("tool_calls"),
                    "finish_reason": response.get("finish_reason"),
                },
                "parsed_calls": calls,
                "correct": verdict["official_valid"],
                "taxonomy": verdict["taxonomy"],
                "official_valid": verdict["official_valid"],
                "official_error": verdict["official_error"],
                "official_error_type": verdict["official_error_type"],
                "parse_ok": parse_ok,
                "parse_repair": repair,
                "parse_channel": channel,
                "finish_reason": response.get("finish_reason"),
                "truncated": response.get("finish_reason") == "length",
                "input_tokens": response["usage"]["prompt_tokens"]
                + row["normalizer_input_tokens"],
                "output_tokens": response["usage"]["completion_tokens"]
                + row["normalizer_output_tokens"],
                "latency": response["latency"] + row["normalizer_latency"],
            }
        )
        return row
    except ApiError as exc:
        row["failure_status"] = "infra_error" if exc.retriable else "request_error"
        row["error"] = str(exc)[:2000]
        row["correct"] = None
        return row
    except Exception as exc:  # a bug must be visible, never a silent empty answer
        row["failure_status"] = "runner_error"
        row["error"] = f"{exc!r}\n{traceback.format_exc()}"[:4000]
        row["correct"] = None
        return row


def limit_by_base(rows: list[dict], limit: int) -> list[dict]:
    """Keep every condition of the first `limit` base items.

    A row limit would cut through a base item and make per-condition coverage
    differ by condition; the smoke-test limit is meant to be per item.
    """
    if not limit:
        return rows
    order: list[str] = []
    seen: set[str] = set()
    for row in rows:
        base_id = row["base_id"]
        if base_id not in seen:
            seen.add(base_id)
            order.append(base_id)
    keep = set(order[:limit])
    return [row for row in rows if row["base_id"] in keep]


def load_done(path: Path, run_fp: str) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    for row in read_jsonl(path):
        if row.get("fingerprint") != run_fp:
            raise SystemExit(
                f"{path} contains rows from a different fingerprint "
                f"({row.get('fingerprint')} != {run_fp}). Use a new --out path."
            )
        if row.get("failure_status") == "ok":
            done.add((row["base_id"], row["condition"]))
    return done


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.api_key = resolve_api_key(args.api_key)
    cfg = load_yaml(args.config)
    for key in ("id", "model_repo", "served_model_name", "mode"):
        if key not in cfg:
            raise SystemExit(f"{args.config}: missing required key {key!r}")
    decoding = load_yaml(ROOT / "configs/decoding.yaml")
    if not args.workers:
        args.workers = int(decoding["max_workers"])

    data_path = Path(args.data)
    system_prompt_path = Path(args.system_prompt_file)
    normalizer_path = Path(args.normalizer_prompt_file)
    retry_path = ROOT / "prompts/retry_prompt_v1.txt"
    system_prompt = system_prompt_path.read_text(encoding="utf-8")
    normalizer_template = normalizer_path.read_text(encoding="utf-8")
    retry_template = retry_path.read_text(encoding="utf-8")

    freeze = check_freeze(
        Path(args.freeze),
        data_path,
        [system_prompt_path, normalizer_path, retry_path],
        require=not args.allow_unfrozen,
        model_cfg=cfg,
        model_cfg_path=Path(args.config),
        provisional=args.provisional,
        allow_unfrozen_model=args.allow_unfrozen_model,
    )
    frozen = bool(freeze)
    args.provisional = bool(freeze.get("provisional"))

    source = load_source()
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        raise SystemExit(f"unknown conditions: {sorted(unknown)}")
    base_ids = None
    if args.base_ids_file:
        base_ids = {
            line.strip()
            for line in Path(args.base_ids_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    rows = load_rows(data_path, set(conditions), base_ids, source)
    if args.limit:
        rows = limit_by_base(rows, args.limit)
    if not rows:
        raise SystemExit("no rows selected")

    if cfg.get("mode") == "prompt":
        import prompt_mode  # fail fast with a clear message if BFCL is not installed

        prompt_mode.build_prompt(source[rows[0]["base_id"]]["tools"], system_prompt)

    fp = fingerprint(
        {
            "data_sha256": sha256_file(data_path),
            "system_prompt": sha256_text(system_prompt),
            "normalizer_prompt": sha256_text(normalizer_template),
            "retry_prompt": sha256_text(retry_template),
            "decoding": decoding,
            "model_repo": cfg["model_repo"],
            "model_revision": cfg.get("revision"),
            "served_model_name": cfg["served_model_name"],
            "tool_mode": cfg.get("mode", "native"),
            "mode": args.mode,
            "retry_on_invalid": bool(args.retry_on_invalid),
            "provisional": bool(args.provisional),
            "checker": checker_metadata(),
        }
    )
    args.run_id = args.run_id or (
        f"{cfg['id']}_{args.mode}" + ("_retry" if args.retry_on_invalid else "")
    )
    out_path = Path(args.out) if args.out else ROOT / "runs/raw" / f"{args.run_id}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / "runs/logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"run id     : {args.run_id}")
    print(f"model      : {cfg['id']} ({cfg['model_repo']} @ {cfg.get('revision')})")
    print(f"tool mode  : {cfg.get('mode', 'native')} | prompt mode: {args.mode}")
    print(f"data       : {data_path} ({len(rows)} rows, {len(set(r['base_id'] for r in rows))} items)")
    print(f"frozen     : {frozen}")
    print(f"fingerprint: {fp[:16]}")
    print(f"out        : {out_path}")

    if args.dry_run:
        preview = []
        for row in rows[:3]:
            item = source[row["base_id"]]
            tools_spec, name_map = to_openai_tools(item["tools"])
            preview.append(
                {
                    "base_id": row["base_id"],
                    "condition": row["condition"],
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": row["user_text"]},
                    ],
                    "tools": tools_spec,
                    "name_map": name_map,
                }
            )
        write_json(log_dir / f"{args.run_id}_dryrun.json", preview)
        print(f"dry run: wrote {len(preview)} request previews to runs/logs/{args.run_id}_dryrun.json")
        return 0

    done = load_done(out_path, fp) if out_path.exists() else set()
    todo = [row for row in rows if (row["base_id"], row["condition"]) not in done]
    print(f"resume     : {len(done)} done, {len(todo)} to run")

    client = ChatClient(
        model=cfg["served_model_name"],
        base_url=args.base_url,
        api_key=args.api_key,
        timeout_s=float(decoding["request_timeout_s"]),
        max_retries=int(decoding["max_retries_infra"]),
    )
    server_models: list[str] = []
    if not args.skip_model_check:
        try:
            server_models = client.list_models()
        except ApiError as exc:
            raise SystemExit(f"cannot reach {args.base_url}: {exc}") from exc
        if cfg["served_model_name"] not in server_models:
            raise SystemExit(
                f"served model {cfg['served_model_name']!r} not found. Server has: {server_models}"
            )
        print(f"server     : {server_models}")

    run_log = {
        "run_id": args.run_id,
        "started_utc": utc_now(),
        "argv": sys.argv,
        "config": cfg,
        "decoding": decoding,
        "data": str(data_path),
        "data_sha256": sha256_file(data_path),
        "rows_selected": len(rows),
        "fingerprint": fp,
        "frozen": frozen,
        "provisional": bool(args.provisional),
        "server_models": server_models,
        "checker": checker_metadata(),
        "counts": {},
    }
    write_json(log_dir / f"{args.run_id}.json", run_log)

    lock = threading.Lock()
    counts: dict[str, int] = {}
    request_errors = 0

    def handle(row: dict) -> dict:
        source_item = source[row["base_id"]]
        tools_spec, name_map = to_openai_tools(source_item["tools"])
        item = {**source_item, **row, "_name_map": name_map}
        return process_item(
            item,
            cfg,
            args,
            client,
            fp,
            frozen,
            system_prompt,
            normalizer_template,
            retry_template,
            tools_spec,
            decoding,
        )

    pool = ThreadPoolExecutor(args.workers)
    out_file = out_path.open("a", encoding="utf-8")
    aborted = False
    try:
        futures = [pool.submit(handle, row) for row in todo]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            with lock:
                out_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_file.flush()
                status = result["failure_status"]
                counts[status] = counts.get(status, 0) + 1
                if status == "request_error":
                    request_errors += 1
            if index % 10 == 0 or index == len(todo):
                print(f"  {index}/{len(todo)} {counts}")
            if (
                index >= MIN_ROWS_BEFORE_ABORT_CHECK
                and request_errors / index > MAX_REQUEST_ERROR_SHARE
            ):
                aborted = True
                for pending in futures:
                    pending.cancel()
                print(
                    f"!! aborting: {request_errors}/{index} request errors. "
                    "Partial rows are kept and the run can resume."
                )
                break
    finally:
        out_file.close()
        pool.shutdown(wait=not aborted, cancel_futures=aborted)

    run_log["finished_utc"] = utc_now()
    run_log["counts"] = counts
    run_log["aborted"] = aborted
    write_json(log_dir / f"{args.run_id}.json", run_log)
    if aborted:
        return 2
    print(f"done -> {out_path}")
    print(f"counts: {counts}")
    if counts.get("infra_error") or counts.get("request_error"):
        print("!! failures recorded; inspect runs/logs and rerun (resume is automatic)")
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
