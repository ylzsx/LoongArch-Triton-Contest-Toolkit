#!/bin/bash
# Run one team's evaluation and produce the inputs that score.py consumes.
#
# Usage:
#   ./run_eval.sh <triton-cpu tree> <output dir> [extended claim list]
#
# The third argument is the team's declared extended-set list (one nodeid per
# line). Only those items are executed; anything not declared counts as "not
# done" and scores nothing. With no claim list the extended section is skipped
# entirely.
#
# Optional environment:
#   PYTHON      python interpreter to use (default: python)
#   WORKERS     xdist workers for the functional sections (default: 4)
#   LIMIT_BASIC / LIMIT_EXT   max items to run per section (debugging aid)
#   SKIP_TUTORIALS=1          skip the tutorial runs (debugging aid)
#
# Outputs inside <output dir>:
#   basic.xml  extended.xml  times.json  logs/*.log  wall.txt  summary.txt
#
# Time budgets follow the evaluation manual: the whole 110 min goes to the
# automated run (20 basic + 30 extended + 60 tutorials); the post-run review and
# report are done by the organisers and are not counted against a team. A section that runs out of budget leaves the remaining items without a
# result, which the scorer treats as not passed.

set -u

TREE=${1:-}
OUT=${2:-}
CLAIM=${3:-}
if [ -z "$TREE" ] || [ -z "$OUT" ]; then
    echo "usage: $0 <triton-cpu tree> <output dir> [extended claim list]" >&2
    exit 2
fi
TREE=$(cd "$TREE" && pwd) || exit 2
HERE=$(cd "$(dirname "$0")" && pwd)
LISTS=$(cd "$HERE/../lists" && pwd)
PYTHON=${PYTHON:-python}
WORKERS=${WORKERS:-4}

BASIC_BUDGET=$((20 * 60))
EXT_BUDGET=$((30 * 60))
TUT_BUDGET=$((60 * 60))
ITEM_TIMEOUT=300

mkdir -p "$OUT/logs" "$OUT/.parts"
cd "$TREE" || exit 2

# Bind to one logical CPU per physical core, preferring the fastest cores.
# The native baseline was measured this way; tutorials must use the same
# placement, otherwise throughput varies by up to 2x between runs.
pick_cores() {
    local want="$1" out=""
    if [ -r /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq ]; then
        out=$(for d in /sys/devices/system/cpu/cpu[0-9]*; do
                  cpu=${d##*/cpu}
                  f=$(cat "$d/cpufreq/cpuinfo_max_freq" 2>/dev/null) || continue
                  c=$(cat "$d/topology/core_id" 2>/dev/null) || continue
                  echo "$f $c $cpu"
              done | sort -rn -k1,1 -s \
                  | awk -v n="$want" '!seen[$2]++ {printf "%s%s", sep, $3; sep=","; if (++k==n) exit}')
    fi
    [ -z "$out" ] && out=$(seq -s, 0 $(( want - 1 )))
    echo "$out"
}
CORES=${CORES:-$(pick_cores "${WORKERS}")}

export TRITON_DEFAULT_BACKEND=cpu
export OMP_NUM_THREADS=1          # functional sections: avoid oversubscription
: "${CC:?set CC to the evaluation clang}"
: "${CXX:?set CXX to the evaluation clang++}"
export PATH=$(dirname "$CC"):$PATH

mapfile -t BASIC < <(cat "$LISTS/basic.nodeids.txt")
if [ -n "$CLAIM" ]; then
    # Validate every claimed id against the published extended list.
    mapfile -t EXT < <(grep -v '^\s*$' "$CLAIM")
    bad=$(comm -23 <(printf '%s\n' "${EXT[@]}" | sort -u) \
                  <(sort -u "$LISTS/extended.nodeids.txt") | head -5)
    if [ -n "$bad" ]; then
        echo "error: claimed nodeid(s) not in the extended list:" >&2
        echo "$bad" >&2
        exit 2
    fi
    echo "declared ${#EXT[@]} extended item(s) from $CLAIM" | tee -a "$OUT/summary.txt"
else
    EXT=()
    echo "no extended claim list: extended section skipped (0 points)" | tee -a "$OUT/summary.txt"
fi
[ -n "${LIMIT_BASIC:-}" ] && BASIC=("${BASIC[@]:0:$LIMIT_BASIC}")
[ -n "${LIMIT_EXT:-}" ] && EXT=("${EXT[@]:0:$LIMIT_EXT}")

elapsed_since() { echo $(( $(date +%s) - $1 )); }

# ---------------------------------------------------------------- functional
# Kernel caches live under the team's run directory (NOT /tmp, which is a
# small RAM-backed tmpfs on the evaluation machines) and are KEPT after the
# run: they document what this team's compiler actually built, for dispute
# resolution and re-tests. Delete only after the scoreboard is finalized.
CACHE_ROOT=${CACHE_ROOT:-$OUT/caches}
mkdir -p "$CACHE_ROOT"
echo "kernel caches: $CACHE_ROOT (retained for disputes/re-tests)" | tee -a "$OUT/summary.txt"

run_section() {  # run_section <name> <budget> <parts-dir>
    local name=$1 budget=$2 parts=$3
    local start=$(date +%s)
    # A fresh cache for the whole section: results must come from this team's
    # compiler, never from kernels left behind by an earlier run.
    local cache="$CACHE_ROOT/$name"
    rm -rf "$cache"
    mkdir -p "$cache"
    export TRITON_CACHE_DIR="$cache"
    echo "=== $name: ${#ARR[@]} item(s), budget ${budget}s (cache $cache)" | tee -a "$OUT/summary.txt"
    local i=0 remaining
    if [ "$name" = "basic" ]; then
        # One pytest run for the whole basic section. The only time limits are
        # the per-item timeout (signal) and the section budget below; a hard
        # hang that never returns to Python is bounded by the section budget.
        remaining=$(( budget - $(elapsed_since "$start") ))
        timeout "$remaining" \
            "$PYTHON" -m pytest "${ARR[@]}" --device cpu -n "$WORKERS" \
            --tb=no -q -p no:randomly \
            --timeout="$ITEM_TIMEOUT" --timeout-method=signal \
            --junitxml="$parts/$name.0.xml" \
            >> "$OUT/logs/$name.log" 2>&1
        echo "  finished in $(( $(elapsed_since "$start") ))s" | tee -a "$OUT/summary.txt"
    else
        # Extended runs per item: it is scored by counting passes, so a hang
        # must not cost the results already collected.
        for id in "${ARR[@]}"; do
            remaining=$(( budget - $(elapsed_since "$start") ))
            [ $remaining -le 30 ] && { echo "  budget exhausted at item $i" | tee -a "$OUT/summary.txt"; break; }
            local t=$ITEM_TIMEOUT
            [ $remaining -lt $t ] && t=$remaining
            local t0=$(date +%s)
            timeout "$t" "$PYTHON" -m pytest "$id" --device cpu --tb=no -q \
                -p no:randomly \
                --timeout="$ITEM_TIMEOUT" --timeout-method=signal \
                --junitxml="$parts/$name.$i.xml" \
                >> "$OUT/logs/$name.log" 2>&1
            local rc=$?
            printf '%s\t%s\t%s\n' "$id" "$rc" "$(( $(date +%s) - t0 ))" \
                >> "$OUT/extended.status.tsv"
            i=$(( i + 1 ))
            if [ $(( i % 10 )) -eq 0 ]; then
                echo "  $i/${#ARR[@]} item(s), $(( $(elapsed_since "$start") ))s elapsed" \
                    | tee -a "$OUT/summary.txt"
            fi
        done
    fi
    unset TRITON_CACHE_DIR
    echo "  done in $(( $(elapsed_since "$start") ))s" | tee -a "$OUT/summary.txt"
}

ARR=("${BASIC[@]}")
run_section basic "$BASIC_BUDGET" "$OUT/.parts"
ARR=("${EXT[@]}")
run_section extended "$EXT_BUDGET" "$OUT/.parts"

"$PYTHON" "$HERE/merge_junit.py" "$OUT/basic.xml" "$OUT"/.parts/basic.*.xml
"$PYTHON" "$HERE/merge_junit.py" "$OUT/extended.xml" "$OUT"/.parts/extended.*.xml
rm -rf "$OUT/.parts"

# ---------------------------------------------------------------- tutorials
: > "$OUT/wall.txt"
if [ -z "${SKIP_TUTORIALS:-}" ]; then
    echo "=== tutorials (budget ${TUT_BUDGET}s, cores ${CORES})" | tee -a "$OUT/summary.txt"
    start=$(date +%s)
    export OMP_NUM_THREADS=4
    while read -r prog limit; do
        remaining=$(( TUT_BUDGET - $(elapsed_since "$start") ))
        [ $remaining -le 30 ] && { echo "  tutorial budget exhausted" | tee -a "$OUT/summary.txt"; break; }
        cap=$(( remaining < limit ? remaining : limit ))
        cache="$CACHE_ROOT/tut-$prog"
        rm -rf "$cache"; mkdir -p "$cache"
        t0=$(date +%s)
        TRITON_CACHE_DIR="$cache" taskset -c "$CORES" timeout "$cap" \
            "$PYTHON" "python/tutorials/cpu/$prog.py" > "$OUT/logs/$prog.log" 2>&1
        rc=$?
        wall=$(( $(date +%s) - t0 ))
        if [ $rc -ne 0 ]; then
            echo "$prog $wall timeout" >> "$OUT/wall.txt"
            echo "  $prog: FAILED (exit=$rc, ${wall}s) → 记 0" | tee -a "$OUT/summary.txt"
        else
            echo "$prog $wall ok" >> "$OUT/wall.txt"
            echo "  $prog: ok (${wall}s)" | tee -a "$OUT/summary.txt"
        fi
    done <<'EOF'
01-vector-add 600
02-fused-softmax 900
03-matrix-multiplication 360
04-blocked-matmul 360
05-layer-norm 900
06-matrix-vector-multiplication 360
EOF
fi

# ---------------------------------------------------------------- times.json
"$PYTHON" - "$OUT" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
times = {}
for line in (out / "wall.txt").read_text().splitlines():
    parts = line.split()
    if len(parts) < 3:
        continue
    prog, wall, state = parts[0], int(parts[1]), parts[2]
    key = prog.split("-")[0]
    times[key] = None if state != "ok" else float(wall)
(out / "times.json").write_text(json.dumps(times, indent=2))
print("times.json:", times)
PY

echo | tee -a "$OUT/summary.txt"
echo "next: python $HERE/score.py --run $OUT --baseline <official-native-baseline.tsv>" \
    | tee -a "$OUT/summary.txt"
