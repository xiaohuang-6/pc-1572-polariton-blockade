#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE || true

if ! command -v python3 >/dev/null 2>&1; then
  echo "ERROR: python3 not found" >&2
  exit 1
fi
PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "Using python3 ($PY_VER)"

# 1. Verify python3 -O and PYTHONOPTIMIZE=1 refusal directly (must exit 2)
set +e
python3 -O scripts/prove_theorem_1.py >/dev/null 2>&1
RC_O=$?
PYTHONOPTIMIZE=1 python3 scripts/prove_theorem_1.py >/dev/null 2>&1
RC_ENV=$?
set -e
if [[ "$RC_O" -ne 2 ]]; then
  echo "ERROR: python3 -O returned $RC_O (expected 2)!" >&2
  exit 1
fi
if [[ "$RC_ENV" -ne 2 ]]; then
  echo "ERROR: PYTHONOPTIMIZE=1 returned $RC_ENV (expected 2)!" >&2
  exit 1
fi
echo "OPT_REFUSAL OK (exit 2)"

# 2. Run all 5 certified theorems + dynamic primary-source audit
python3 -B scripts/prove_theorem_1.py
python3 -B scripts/prove_theorem_2.py
python3 -B scripts/prove_theorem_3.py
python3 -B scripts/prove_theorem_4.py
python3 -B scripts/prove_theorem_5.py
python3 -B scripts/audit_literature.py

# 3. Compile & run zero-dependency ISO C++17 cross-check (-Werror) in a temp binary
TMPBIN="$(mktemp "${TMPDIR:-/tmp}/pc1572_crosscheck.XXXXXX")"
trap 'rm -f "$TMPBIN"' EXIT
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic scripts/crosscheck.cpp -o "$TMPBIN"
"$TMPBIN"
python3 -B scripts/compare_cpp.py

# 4. Run 32 adversarial math/code, CLI-refusal, and manifest tamper tests
python3 -B scripts/tamper_tests.py

# 5. Verify manifest.json SHA-256 hashes (if manifest exists)
if [[ -f manifest.json ]]; then
  python3 -B - <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(".")
mf = json.loads((root / "manifest.json").read_text())
bad = []
for rel, expected in sorted(mf["files"].items()):
    p = root / rel
    if not p.is_file():
        bad.append(f"MISSING:{rel}")
        continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != expected:
        bad.append(f"MISMATCH:{rel}")
if bad:
    print("MANIFEST FAIL:", bad, file=sys.stderr)
    sys.exit(1)
print(f"MANIFEST OK: {len(mf['files'])} files verified")
PY
else
  echo "MANIFEST SKIPPED (not yet generated)"
fi

# 6. Check PYC_COUNT and LEAK_HITS
PYC_COUNT="$(find "$ROOT" -maxdepth 4 \( -name '*.pyc' -o -name '__pycache__' \) | wc -l | tr -d ' ')"
if [[ "$PYC_COUNT" != "0" ]]; then
  echo "ERROR: PYC_COUNT=$PYC_COUNT" >&2
  exit 1
fi
LEAK_HITS="$(python3 -B - <<'PY'
import re
from pathlib import Path
root = Path(".")
pats = [
    re.compile("/pscratch/" + "sd/x/" + "xhu" + "ang6"),
    re.compile("/global/" + "(homes|u1)/x/" + "xhu" + "ang6"),
    re.compile("\\bxhu" + "ang6\\b"),
    re.compile("xiao\\.huang" + "@alumni\\.emory\\.edu", re.I),
    re.compile("gh" + "p_[A-Za-z0-9]{20,}"),
    re.compile("github_" + "pat_[A-Za-z0-9_]{20,}"),
    re.compile("perlmutter" + "\\.nersc\\.gov", re.I),
    re.compile("nid" + "00\\d{4}"),
]
hits = 0
for p in sorted(root.rglob("*")):
    if not p.is_file() or ".git" in p.parts:
        continue
    if p.suffix.lower() in {".pdf", ".tex"}:
        print("FORBIDDEN_FILE:", p)
        hits += 1
    txt = p.read_text(errors="ignore")
    for pat in pats:
        if pat.search(txt):
            print("LEAK:", p, pat.pattern)
            hits += 1
print(hits)
PY
)"
LEAK_VAL="$(echo "$LEAK_HITS" | tail -n 1)"
echo "PYC_COUNT=$PYC_COUNT LEAK_HITS=$LEAK_VAL"
if [[ "$LEAK_VAL" != "0" ]]; then
  echo "$LEAK_HITS" >&2
  exit 1
fi
echo "VERIFY_SH PASS"
