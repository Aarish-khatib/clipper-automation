"""QA every exported clip and print one line each (dev helper, not part of the product)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PY = sys.executable
HERE = Path(__file__).resolve().parent.parent  # scripts/
YT = HERE.parent / "youtube" / "videos"
INSTA = HERE.parent / "insta" / "videos"


def qa(path: Path) -> dict:
    proc = subprocess.run([PY, "-m", "cg.qa", str(path), "--json"], cwd=HERE,
                          capture_output=True, text=True)
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"verdict": "PARSE_ERROR", "raw": proc.stdout[-300:] + proc.stderr[-300:]}


def main() -> int:
    rows = []
    for folder in (YT, INSTA):
        for path in sorted(folder.glob("*.mp4")):
            rows.append((folder.parent.name, path, qa(path)))
    for platform, path, data in rows:
        verdict = data.get("verdict")
        if isinstance(verdict, dict):
            verdict = verdict.get("result") or verdict.get("label") or "?"
        bad = data.get("failures") or data.get("failed_checks") or ""
        print(f"{platform:5s} {path.stem:42s} {str(verdict):5s} {bad}")
    fails = sum(1 for _, _, d in rows
                if str(d.get("verdict", "")).upper().find("PASS") < 0)
    print(f"\n{fails} of {len(rows)} clips fail QA")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
