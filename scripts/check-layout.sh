#!/bin/sh
# Offline verification against a local, pinned Tensor Layout Lab source tree.
set -eu
: "${LAB_ROOT:?Set LAB_ROOT to the pinned Tensor Layout Lab checkout}"
export CDPATH=
PYTHONPATH="$(cd "$LAB_ROOT" && pwd -P)"
export PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-python3}
case "$py" in
    /*) ;;
    */*) py="$PWD/$py" ;;
esac
cd "$(dirname "$0")/.."

"$py" - <<'PY'
import os
from pathlib import Path
from engine.layout_proof import lab_root

if lab_root() != Path(os.environ["PYTHONPATH"]):
    raise SystemExit("Imported Tensor Layout Lab differs from LAB_ROOT")
PY

for suite in flash_source flash_ownership layout_proof; do
    "$py" -m unittest discover -s tests -p "test_$suite.py"
done

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
PYTHONHASHSEED=12 "$py" -m engine.layout_proof --extended \
    --output "$work/results.json" --evidence "$work/queries"
PYTHONHASHSEED=91 "$py" -m engine.layout_proof --extended \
    --output "$work/replay.json" --replay "$work/queries"

"$py" - "$work" <<'PY'
import json
from pathlib import Path
import sys
from layoutlab.oracle import replay_refutation

work = Path(sys.argv[1])
expected = json.loads(Path("reports/layout-proof.json").read_text())
actual = json.loads((work / "results.json").read_text())
audit = json.loads((work / "replay.json").read_text())
count = actual["proved"] + actual["refuted"]
if audit.pop("replayed") != count or audit != actual:
    raise SystemExit("Replayed evidence differs from generated results")

# A valid counterexample can differ across solver runs. Check each published
# witness against the regenerated spec instead of comparing witness coordinates.
controls = expected.pop("negative_controls")
current = actual.pop("negative_controls")
if current.keys() != controls.keys():
    raise SystemExit("Published negative control names differ")
for name, control in controls.items():
    spec = json.loads((work / "queries" / name / "spec.json").read_text())
    if control["reason"] != current[name]["reason"] or not replay_refutation(spec, control["witness"]):
        raise SystemExit(f"Invalid published counterexample for {name}")
for key in sorted(expected.keys() | actual.keys()):
    if key not in actual or key not in expected or actual[key] != expected[key]:
        raise SystemExit(f"Mismatch with reports/layout-proof.json for {key}")
print(f"Verified {actual['cases']} cases, {actual['queries']} queries and {count} replays")
PY
