"""Verify the frozen benchmark against the SHA-256 hashes in FREEZE.json.

Every file listed in the freeze is hashed and compared. The script is
read-only and uses the standard library only, so it runs in CI and on a fresh
clone before any dependency is installed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", default=str(ROOT / "data/validated/FREEZE.json"))
    args = parser.parse_args(argv)

    freeze = json.loads(Path(args.freeze).read_text(encoding="utf-8"))
    if freeze.get("synthetic"):
        print("FAIL: FREEZE.json is marked synthetic", file=sys.stderr)
        return 2

    entries = freeze.get("files") or []
    if not entries:
        print("FAIL: FREEZE.json lists no files", file=sys.stderr)
        return 2

    missing: list[str] = []
    changed: list[tuple[str, str, str]] = []
    for entry in entries:
        path = ROOT / entry["path"]
        if not path.exists():
            missing.append(entry["path"])
            continue
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            changed.append((entry["path"], entry["sha256"], actual))

    print("frozen: {}".format(freeze.get("created_utc", "unknown")))
    print("files: {} listed, {} missing, {} changed".format(len(entries), len(missing), len(changed)))
    for path in missing:
        print("  missing  {}".format(path))
    for path, expected, actual in changed:
        print("  changed  {}\n           expected {}\n           actual   {}".format(path, expected, actual))
    if missing or changed:
        return 1

    print("OK: every frozen file matches its recorded SHA-256")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())