"""Regenerate deterministic datasets and run every exercise in code/.

Run from the project root:
    python run_all.py
"""
from __future__ import annotations

import importlib.metadata
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
LOG_FILE = RESULTS / "run_all.txt"
RESULTS.mkdir(exist_ok=True)


def run_command(command: list[str], label: str, timeout: int = 90) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        output = completed.stdout.rstrip()
        return completed.returncode, output
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout or ""
        if isinstance(partial, bytes):
            partial = partial.decode("utf-8", errors="replace")
        return 124, f"TIMEOUT after {timeout}s\n{partial}".rstrip()


lines: list[str] = []
lines.append("UET.AI2010 - Buoi 8: ma nguon va du lieu")
lines.append(f"Executed at: {datetime.now().astimezone().isoformat(timespec='seconds')}")
lines.append(f"Python: {sys.version.split()[0]}")
for package in ("numpy", "pandas", "scikit-learn", "matplotlib"):
    try:
        lines.append(f"{package}: {importlib.metadata.version(package)}")
    except importlib.metadata.PackageNotFoundError:
        lines.append(f"{package}: NOT INSTALLED")

code, output = run_command([sys.executable, "gen_data.py"], "generate data")
lines.extend(["", "===== Generate datasets =====", output or "(no output)", f"Exit code: {code}"])
failed = code != 0

for script in sorted((ROOT / "code").glob("*.py")):
    lines.extend(["", f"===== {script.relative_to(ROOT).as_posix()} ====="])
    code, output = run_command([sys.executable, script.relative_to(ROOT).as_posix()], script.name)
    lines.append(output or "(no output)")
    lines.append(f"Exit code: {code}")
    failed = failed or code != 0

passed = sum(1 for block in lines if block == "Exit code: 0")
summary = f"\nSUMMARY: {passed}/{len(list((ROOT / 'code').glob('*.py'))) + 1} commands completed with exit code 0."
lines.append(summary)
LOG_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print(f"\nSaved full log to: {LOG_FILE.relative_to(ROOT)}")
sys.exit(1 if failed else 0)
