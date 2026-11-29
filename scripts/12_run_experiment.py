#!/usr/bin/env python3
"""Run one served model through direct + normalize (+ English control) modes.

The vLLM server must already be running (see configs/models/README.md).

    python scripts/run_experiment.py --config configs/models/qwen3_coder_30b_a3b.yaml \
        --base-url http://127.0.0.1:8000/v1

Each run is resumable.  A model is finished when every selected row is `ok`;
rerun the same command after an interruption.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import run_eval  # noqa: E402
from common import ROOT, load_source, load_yaml, read_json, read_jsonl, utc_now, write_json  # noqa: E402

MODES = ["direct", "normalize"]


def gpu_snapshot() -> dict:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return {"available": proc.returncode == 0, "gpus": proc.stdout.strip(), "error": proc.stderr.strip()}
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "error": repr(exc)}


def coverage(out_path: Path, expected: dict[str, int]) -> dict:
    rows = read_jsonl(out_path)
    ok = Counter(row["condition"] for row in rows if row.get("failure_status") == "ok")
    total = Counter(row["condition"] for row in rows)
    return {
        "out": out_path.name,
        "ok": dict(ok),
        "total": dict(total),
        "expected": expected,
        "complete": all(ok.get(condition, 0) >= count for condition, count in expected.items()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument(
        "--api-key",
        default=None,
        help="bearer token; defaults to $BFCL_API_KEY so it never enters argv or the run log",
    )
    parser.add_argument("--data", default=None, help="defaults to the frozen dataset")
    parser.add_argument("--freeze", default=str(ROOT / "data/validated/FREEZE.json"))
    parser.add_argument("--control-file", default=None, help="defaults to the frozen control set")
    parser.add_argument(
        "--provisional",
        action="store_true",
        help="run against a provisional (pre-audit) freeze; names runs *_provisional",
    )
    parser.add_argument("--modes", default="direct,normalize")
    parser.add_argument("--english-control", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--allow-unfrozen-model",
        action="store_true",
        help="model is API-served and absent from FREEZE.json; dataset hashes stay enforced",
    )
    parser.add_argument("--run-tag", default="")
    args = parser.parse_args(argv)
    args.api_key = run_eval.resolve_api_key(args.api_key)

    cfg = load_yaml(args.config)
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    unknown = set(modes) - set(MODES)
    if unknown:
        raise SystemExit(f"unknown modes: {sorted(unknown)}")

    freeze = read_json(Path(args.freeze))
    if not freeze or freeze.get("synthetic"):
        raise SystemExit("no real FREEZE.json; run scripts/10_freeze.py after the audit")
    if freeze.get("provisional") and not args.provisional:
        raise SystemExit(
            "{} is provisional; rerun with --provisional so runs are marked provisional".format(
                args.freeze
            )
        )
    if args.provisional and not freeze.get("provisional"):
        raise SystemExit("--provisional was given but {} is a canonical freeze".format(args.freeze))
    if args.provisional and not args.run_tag:
        args.run_tag = "_provisional"
    if args.provisional:
        print("!! PROVISIONAL RUN: the human audit has not run. Never report these numbers.")

    if args.data is None:
        args.data = freeze["dataset"]["path"]
        if not Path(args.data).is_absolute():
            args.data = str(ROOT / args.data)
    if args.control_file is None:
        args.control_file = freeze["english_control"]["path"]
        if not Path(args.control_file).is_absolute():
            args.control_file = str(ROOT / args.control_file)

    rows = read_jsonl(args.data)
    expected = Counter(row["condition"] for row in rows)
    if args.limit:
        expected = Counter({condition: min(count, args.limit) for condition, count in expected.items()})

    started = utc_now()
    experiment = {
        "started_utc": started,
        "config": cfg,
        "base_url": args.base_url,
        "modes": modes,
        "english_control": args.english_control,
        "data": args.data,
        "freeze": args.freeze,
        "provisional": bool(args.provisional),
        "freeze_sha256": freeze["dataset"]["sha256"],
        "gpu": gpu_snapshot(),
        "runs": [],
    }
    print(f"model      : {cfg['id']} ({cfg['model_repo']} @ {cfg.get('revision')})")
    print(f"GPU        : {experiment['gpu'].get('gpus') or experiment['gpu'].get('error')}")
    print(f"freeze     : {freeze['dataset']['sha256'][:16]}")

    failures = 0
    for mode in modes:
        out = ROOT / "runs/raw" / f"{cfg['id']}_{mode}{args.run_tag}.jsonl"
        run_args = [
            "--config", args.config,
            "--data", args.data,
            "--freeze", args.freeze,
            "--mode", mode,
            "--base-url", args.base_url,
            "--api-key", args.api_key,
            "--out", str(out),
            "--run-id", f"{cfg['id']}_{mode}{args.run_tag}",
        ]
        if args.provisional:
            run_args.append("--provisional")
        if args.allow_unfrozen_model:
            run_args.append("--allow-unfrozen-model")
        if args.workers:
            run_args += ["--workers", str(args.workers)]
        if args.limit:
            run_args += ["--limit", str(args.limit)]
        print(f"\n== {mode} -> {out}")
        code = run_eval.main(run_args)
        status = coverage(out, dict(expected)) if out.exists() else {"complete": False}
        experiment["runs"].append({"mode": mode, "exit_code": code, "coverage": status})
        if code != 0:
            failures += 1
            print(f"!! {mode} exited {code}; stopping this model")
            break

        if mode == "normalize" and args.english_control:
            control_ids = Path(args.control_file)
            control_out = ROOT / "runs/raw" / f"{cfg['id']}_english_normalize{args.run_tag}.jsonl"
            print(f"\n== english control -> {control_out}")
            control_args = [
                "--config", args.config,
                "--data", args.data,
                "--freeze", args.freeze,
                "--mode", "normalize",
                "--conditions", "english",
                "--base-ids-file", str(control_ids),
                "--base-url", args.base_url,
                "--api-key", args.api_key,
                "--out", str(control_out),
                "--run-id", f"{cfg['id']}_english_normalize{args.run_tag}",
            ]
            if args.provisional:
                control_args.append("--provisional")
            if args.allow_unfrozen_model:
                control_args.append("--allow-unfrozen-model")
            if args.workers:
                control_args += ["--workers", str(args.workers)]
            code = run_eval.main(control_args)
            n_control = len([line for line in control_ids.read_text(encoding="utf-8").splitlines() if line.strip()])
            status = coverage(control_out, {"english": n_control}) if control_out.exists() else {"complete": False}
            experiment["runs"].append(
                {"mode": "english_normalize", "exit_code": code, "coverage": status}
            )
            if code != 0:
                failures += 1

    experiment["finished_utc"] = utc_now()
    experiment["failures"] = failures
    log_dir = ROOT / "runs/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"experiment_{cfg['id']}_{int(time.time())}.json"
    write_json(log_path, experiment)
    print(f"\nlog -> {log_path}")

    if any(not run["coverage"].get("complete") for run in experiment["runs"]):
        print("!! some runs are incomplete; rerun this command to resume")
        return 1
    print(f"model {cfg['id']} complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
