#!/usr/bin/env bash
# Run the PR's unit tests (CPU + CUDA) and lpm's existing tests on the GPU box.
# Logs land in benchmarks/sglang_pr/results/ (tracked; small).
#   conda activate /workspace/peek-env-sglmain && bash benchmarks/sglang_pr/test.sh
set -uo pipefail
SGL="${SGL:-/workspace/sglang-pending-tree}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/results/unit_$(date +%m%d_%H%M%S)"; mkdir -p "$OUT"
git -C "$SGL" rev-parse HEAD > "$OUT/sglang_commit.txt"

cd "$SGL"
rc=0
python -m pytest -v -rs test/registered/unit/managers/test_peek_lpm_policy.py \
  2>&1 | tee "$OUT/test_peek_lpm_policy.log" || rc=1
# lpm itself must be unchanged by the refactor of _compute_prefix_matches.
python -m pytest -q test/registered/unit/managers/test_schedule_policy.py \
  test/registered/unit/managers/test_uniboost_policy.py \
  2>&1 | tee "$OUT/test_schedule_policy.log" || rc=1

# A skipped CUDA/peek class means the parity check did not actually run.
if grep -q "SKIPPED" "$OUT/test_peek_lpm_policy.log"; then
  echo "WARNING: some peek-lpm tests were skipped (see -rs summary above)"
fi
echo "logs -> $OUT"
exit $rc
