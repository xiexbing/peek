#!/usr/bin/env bash
# s15 cell C rerun on sglang's peek-lpm branch: per-pass ordering cost of
#   lpm-rust   --schedule-policy lpm, Rust tree core (sglang's default)
#   lpm-py     --schedule-policy lpm, Python tree core
#   peek-lpm   --schedule-policy peek-lpm (selects the Python core itself)
# Workload = s15 cell C: 100 groups x 4096-token LooGLE prefixes, N=1000, warmup
# 200, decode 128, concurrency 100, Zipf 1.0; rates moderate (4/s) and light (1.5/s).
#
#   conda activate /workspace/peek-env-sglmain
#   bash benchmarks/sglang_pr/overhead.sh                 # all arms, both rates
#   ARMS="lpm-rust peek-lpm" RATES=moderate bash benchmarks/sglang_pr/overhead.sh
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${PY:-$(command -v python)}"
MODEL="${MODEL:-Qwen/Qwen3-32B}"
MEM_FRAC="${MEM_FRAC:-0.88}"
PORT="${PORT:-30000}"
ARMS="${ARMS:-lpm-rust lpm-py peek-lpm}"
RATES="${RATES:-moderate light}"
SEED="${SEED:-42}"
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}" HF_HUB_CACHE="${HF_HOME:-/workspace/.cache/huggingface}/hub"
OUT="${OUT:-$HERE/results/overhead_$(date +%m%d_%H%M%S)}"; mkdir -p "$OUT"
SGL="${SGL:-/workspace/sglang-pending-tree}"
git -C "$SGL" rev-parse HEAD > "$OUT/sglang_commit.txt" 2>/dev/null || true
git -C "$REPO" rev-parse HEAD > "$OUT/peek_commit.txt"

rate_of() { case "$1" in light) echo 1.5 ;; moderate) echo 4 ;; heavy) echo 8 ;; burst) echo 400 ;; esac; }

kill_server() {
  pkill -f "sglang.launch_server.*--port $PORT" 2>/dev/null || true
  for _ in $(seq 1 20); do pgrep -f "sglang.launch_server.*--port $PORT" >/dev/null || break; sleep 2; done
  pkill -9 -f "sglang.launch_server.*--port $PORT" 2>/dev/null || true
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do kill -9 "$p" 2>/dev/null || true; done
  sleep 3
}

launch() {  # $1=arm $2=dir
  local arm="$1" dir="$2" sched core_env=()
  case "$arm" in
    lpm-rust) sched=lpm;      core_env=(SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=rust) ;;
    lpm-py)   sched=lpm;      core_env=(SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python) ;;
    peek-lpm) sched=peek-lpm; core_env=() ;;
    *) echo "unknown arm $arm"; return 1 ;;
  esac
  kill_server
  env "${core_env[@]}" PYTHONPATH="$HERE/timing${PYTHONPATH:+:$PYTHONPATH}" \
      SGLANG_PR_TIMING_PATH="$dir/timing_{pid}.json" \
      "$PY" -m sglang.launch_server --model "$MODEL" --mem-fraction-static "$MEM_FRAC" \
        --schedule-policy "$sched" --enable-cache-report --enable-metrics \
        --host 127.0.0.1 --port "$PORT" --log-level info ${EXTRA_ARGS:-} >"$dir/server.log" 2>&1 &
  for i in $(seq 1 400); do
    sleep 3
    [[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health")" == 200 ]] && { echo "  ready ${i}x3s"; return 0; }
    pgrep -f "sglang.launch_server.*--port $PORT" >/dev/null || break
  done
  echo "  server failed (see $dir/server.log)"; return 1
}

for rl in $RATES; do
  for arm in $ARMS; do
    dir="$OUT/${rl}_${arm}"; mkdir -p "$dir"
    echo "[sglang_pr] $arm @ $rl ($(rate_of "$rl") req/s)"
    launch "$arm" "$dir" || continue
    grep -m2 "peek-lpm:" "$dir/server.log" || true   # walk vs per-request matching
    curl -s -X POST "http://127.0.0.1:$PORT/flush_cache" >/dev/null || true
    ( while true; do curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^sglang:num_queue_reqs/ {print $NF}' >> "$dir/queue.txt"; sleep 2; done ) &
    qpid=$!
    "$PY" "$REPO/tests/bench/bench_shared_prompts.py" \
      --endpoint "http://127.0.0.1:$PORT/v1/chat/completions" --model "$MODEL" \
      --n "${N:-1000}" --groups 100 --prefix-tokens 4096 --max-tokens 128 \
      --distribution zipf --zipf-alpha 1.0 --rate "$(rate_of "$rl")" --concurrency "${CONCURRENCY:-100}" \
      --seed "$SEED" --warmup-reqs 200 --ttft-slo-ms 2000 --tpot-slo-ms 100 --e2e-slo-ms 60000 \
      --label "$arm" --output "$dir/bench.json" --save-per-request >"$dir/bench.log" 2>&1
    kill "$qpid" 2>/dev/null
    sleep 5   # let the scheduler's periodic dump land
    kill_server
  done
done

"$PY" - "$OUT" <<'PY' | tee "$OUT/summary.txt"
import glob, json, os, sys
print(f"{'run':24s} {'passes':>7} {'us/pass':>9} {'us/pass(q>0)':>13} {'avg q':>6} {'walk':>6} {'fallbk':>6} {'ttft p50':>9} {'thru':>7}")
for d in sorted(glob.glob(sys.argv[1] + "/*_*")):
    ts = [json.load(open(f)) for f in glob.glob(d + "/timing_*.json")]
    t = max(ts, key=lambda x: x["calls"]) if ts else None   # the scheduler process
    b = json.load(open(d + "/bench.json")) if os.path.exists(d + "/bench.json") else {}
    def g(sec, k):
        return b.get(sec, {}).get(k, float("nan"))
    if not t or not t["calls"]:
        print(f"{os.path.basename(d):24s} no timing"); continue
    print(f"{os.path.basename(d):24s} {t['calls']:7d} {t['ns']/t['calls']/1e3:9.1f} "
          f"{(t['nonempty_ns']/max(1,t['nonempty_calls']))/1e3:13.1f} {t['queue_sum']/t['calls']:6.1f} "
          f"{t['walk']:6d} {t['walk_fallback']:6d} {g('ttft_ms','p50'):9.1f} {g('throughput','request_per_s'):7.2f}")
PY
echo "results -> $OUT"
