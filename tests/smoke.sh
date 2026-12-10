#!/usr/bin/env bash
# Offline smoke test: no GPU, simulator, server or LLM needed.
#   bash tests/smoke.sh
# 1. every shell script parses (bash -n), every Python file compiles;
# 2. the broker's head validator accepts a well-formed head and rejects malformed ones;
# 3. the server-side override validator (carla/harness/headio.py) does the same, if torch is installed;
# 4. no site-specific paths or credentials are left in the tree.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python3}; fail=0
ok() { echo "  ok   $1"; }; bad() { echo "  FAIL $1"; fail=1; }

echo "[1] syntax"
n=0; while IFS= read -r f; do bash -n "$f" 2>/dev/null || bad "bash -n $f"; n=$((n+1)); done < <(find . -name '*.sh' -not -path './.git/*')
ok "$n shell scripts parse"
n=0; while IFS= read -r f; do "$PY" -c "import ast,sys; ast.parse(open(sys.argv[1]).read(), sys.argv[1])" "$f" 2>/dev/null || bad "parse $f"; n=$((n+1)); done \
  < <(find . -name '*.py' -not -path './.git/*'; ls harness/template*/bin/trial)
ok "$n Python files parse"

echo "[2] broker head validator"
"$PY" - <<'PY' && ok "broker_carla.load_head" || bad "broker_carla.load_head"
import importlib.util, sys, tempfile, os
import numpy as np
spec = importlib.util.spec_from_file_location("broker_carla", "harness/broker_carla.py")
b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
from pathlib import Path
d = tempfile.mkdtemp()
good = {k: np.zeros(s, np.float32) for k, s in b.HEAD_SHAPES.items()}
p = Path(d, "good.npz"); np.savez(p, **good); b.load_head(p)
def must_fail(name, h):
    q = Path(d, name + ".npz"); np.savez(q, **h)
    try: b.load_head(q)
    except Exception: return
    raise SystemExit(f"accepted a malformed head: {name}")
k0 = next(iter(good))
must_fail("nan", {**good, k0: np.full(good[k0].shape, np.nan, np.float32)})
must_fail("huge", {**good, k0: np.full(good[k0].shape, 1e5, np.float32)})
must_fail("shape", {**good, k0: np.zeros((3,), np.float32)})
must_fail("extra", {**good, "extra": np.zeros(1, np.float32)})
must_fail("missing", {k: v for k, v in good.items() if k != k0})
PY

echo "[3] server override validator"
if "$PY" -c "import torch" 2>/dev/null; then
"$PY" - <<'PY' && ok "headio.load_override_bytes" || bad "headio.load_override_bytes"
import io, sys
import numpy as np
sys.path.insert(0, "carla/harness"); import headio
def npz(h):
    b = io.BytesIO(); np.savez(b, **h); return b.getvalue()
good = {k: np.zeros(s, np.float32) for k, s in headio.SHAPES.items()}
headio.load_override_bytes(npz(good))
k0 = next(iter(good))
for h in ({**good, k0: np.full(good[k0].shape, np.inf, np.float32)}, {**good, "x": np.zeros(1, np.float32)}):
    try: headio.load_override_bytes(npz(h))
    except Exception: continue
    raise SystemExit("headio accepted a malformed head")
PY
else echo "  skip (torch not installed)"; fi

echo "[4] hygiene"
if grep -rInE '((^|[ "=:(])/(data|root|home|Users)/[A-Za-z]+/|sk-[A-Za-z0-9]{20,}|[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}:[0-9]+)' \
     --exclude-dir=.git --exclude=smoke.sh . ; then bad "site-specific path, key or address found"; else ok "no site paths, keys or addresses"; fi

[ $fail -eq 0 ] && echo "smoke test passed" || { echo "smoke test FAILED"; exit 1; }
