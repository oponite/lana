#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/../.." && pwd)
EXPERIMENT_DIR="$ROOT_DIR/experiments/sparse_memory"
BUILD_DIR=${LANA_BUILD_DIR:-"$ROOT_DIR/build"}
LANA="$BUILD_DIR/lana"
VM="$BUILD_DIR/lanavm"
MAX_EXPERTS=${SPARSE_MEMORY_MAX_EXPERTS:-2048}

if [ ! -x "$LANA" ] || [ ! -x "$VM" ]; then
    echo "build/lana and build/lanavm are required; set LANA_BUILD_DIR" >&2
    exit 1
fi
if [ ! -x /usr/bin/time ]; then
    echo "/usr/bin/time is required for peak RSS on macOS" >&2
    exit 1
fi

mkdir -p "$EXPERIMENT_DIR/results"
RUN_DIR=$(mktemp -d "$EXPERIMENT_DIR/results/run.XXXXXX")
TMP_DIR=$(mktemp -d /tmp/lana-sparse-memory.XXXXXX)
trap 'rm -rf "$TMP_DIR"' EXIT
mkdir -p "$RUN_DIR/models" "$RUN_DIR/quality" "$RUN_DIR/benchmarks" "$RUN_DIR/logs"

compile_source() {
    local source="$1"
    "$LANA" compile "$EXPERIMENT_DIR/$source.lana" -o "$TMP_DIR/$source.labc" >"$RUN_DIR/logs/$source.compile.log" 2>&1
    "$VM" verify "$TMP_DIR/$source.labc" >"$RUN_DIR/logs/$source.verify.log"
}

run_program() {
    local label="$1"
    local source="$2"
    shift 2
    "$VM" run "$TMP_DIR/$source.labc" --seed 2109014 --memory-limit-mib 256 --instruction-limit 50000000 -- "$@" >"$RUN_DIR/logs/$label.log" 2>&1
}

run_benchmark() {
    local count="$1"
    local name="$2"
    local mode="$3"
    local cache="$4"
    local phase="$5"
    local target="$RUN_DIR/benchmarks/$count/$name-$phase"
    local raw_stats="$target.stats.raw"
    local raw_rss="$target.rss.raw"
    mkdir -p "$RUN_DIR/benchmarks/$count"
    /usr/bin/time -l -o "$raw_rss" "$VM" run "$TMP_DIR/benchmark.labc" --seed 2109014 --stats --memory-limit-mib 256 --instruction-limit 50000000 -- \
        "$RUN_DIR" "$count" "$mode" "$cache" "$phase" "$target.json" >"$RUN_DIR/logs/benchmark-$count-$name-$phase.log" 2>"$raw_stats"
    sed -n 's/^LANAVM_STATS //p' "$raw_stats" >"$target.stats.json"
    awk '/peak memory footprint/ {printf "%.3f\n", $1 / 1048576.0}' "$raw_rss" >"$target.rss"
    test -s "$target.stats.json"
    test -s "$target.rss"
}

mark_blocked() {
    local count="$1"
    local stage="$2"
    printf '{"expert_count":%s,"stage":"%s","status":"blocked"}\n' "$count" "$stage" >"$RUN_DIR/blocked-$count.json"
}

run_scale() {
    local count="$1"
    local offset=0
    mkdir -p "$RUN_DIR/quality/$count/dense" "$RUN_DIR/quality/$count/learned" "$RUN_DIR/quality/$count/random" "$RUN_DIR/quality/$count/perfect" "$RUN_DIR/quality/$count/all"
    if ! run_program "$count-generate" generate "$RUN_DIR" "$count"; then mark_blocked "$count" generate; return 1; fi
    if ! run_program "$count-dense" train_dense "$RUN_DIR" "$count"; then mark_blocked "$count" train_dense; return 1; fi
    if [ "$count" -gt 8 ]; then
        for ((bit=0; bit<$(root_bits_for "$count"); bit++)); do
            if ! run_program "$count-router-root-$bit" train_router "$RUN_DIR" "$count" "$((-bit - 1))"; then mark_blocked "$count" train_router_root; return 1; fi
        done
        if ! run_program "$count-router-pack" pack_router "$RUN_DIR" "$count"; then mark_blocked "$count" pack_router; return 1; fi
        rm -f "$RUN_DIR/models/$count"/router-root-bit-*.json
    fi
    for ((bank=0; bank<count/8; bank++)); do
        if ! run_program "$count-router-bank-$bank" train_router "$RUN_DIR" "$count" "$bank"; then mark_blocked "$count" train_router_bank; return 1; fi
    done
    for ((expert=0; expert<count; expert++)); do
        if ! run_program "$count-expert-$expert" train_experts "$RUN_DIR" "$count" "$expert"; then mark_blocked "$count" train_experts; return 1; fi
    done
    while [ "$offset" -lt 8192 ]; do
        if ! run_program "$count-dense-$offset" infer_dense "$RUN_DIR" "$count" "$offset" 256 "$RUN_DIR/quality/$count/dense/test-$offset.json"; then mark_blocked "$count" infer_dense; return 1; fi
        if ! run_program "$count-learned-$offset" infer_sparse "$RUN_DIR" "$count" learned 4 "$offset" 256 "$RUN_DIR/quality/$count/learned/test-$offset.json"; then mark_blocked "$count" infer_sparse; return 1; fi
        if [ "$count" -eq 8 ]; then
            if ! run_program "$count-random-$offset" infer_sparse "$RUN_DIR" "$count" random 4 "$offset" 256 "$RUN_DIR/quality/$count/random/test-$offset.json"; then mark_blocked "$count" infer_random; return 1; fi
            if ! run_program "$count-perfect-$offset" infer_sparse "$RUN_DIR" "$count" perfect 4 "$offset" 256 "$RUN_DIR/quality/$count/perfect/test-$offset.json"; then mark_blocked "$count" infer_perfect; return 1; fi
            if ! run_program "$count-all-$offset" infer_sparse "$RUN_DIR" "$count" all 0 "$offset" 256 "$RUN_DIR/quality/$count/all/test-$offset.json"; then mark_blocked "$count" infer_all; return 1; fi
        fi
        offset=$((offset + 256))
    done
    if ! run_benchmark "$count" baseline baseline 0 warm; then mark_blocked "$count" benchmark_baseline; return 1; fi
    if ! run_benchmark "$count" Router router 0 warm; then mark_blocked "$count" benchmark_router; return 1; fi
    for phase in cold warm throughput; do
        if ! run_benchmark "$count" Dense dense 0 "$phase"; then mark_blocked "$count" benchmark_dense; return 1; fi
        if ! run_benchmark "$count" Sparse-0 learned 0 "$phase"; then mark_blocked "$count" benchmark_sparse0; return 1; fi
        if ! run_benchmark "$count" Sparse-1 learned 1 "$phase"; then mark_blocked "$count" benchmark_sparse1; return 1; fi
        if ! run_benchmark "$count" Sparse-4 learned 4 "$phase"; then mark_blocked "$count" benchmark_sparse4; return 1; fi
        if [ "$count" -eq 8 ]; then
            if ! run_benchmark "$count" Random-4 random 4 "$phase"; then mark_blocked "$count" benchmark_random; return 1; fi
            if ! run_benchmark "$count" Perfect-4 perfect 4 "$phase"; then mark_blocked "$count" benchmark_perfect; return 1; fi
            if ! run_benchmark "$count" All-expert all 0 "$phase"; then mark_blocked "$count" benchmark_all; return 1; fi
        fi
    done
    : >"$RUN_DIR/completed-$count"
    return 0
}

root_bits_for() {
    case "$1" in
        8) echo 0 ;;
        32) echo 2 ;;
        128) echo 4 ;;
        512) echo 6 ;;
        2048) echo 8 ;;
        *) return 1 ;;
    esac
}

for source in generate train_dense train_router pack_router train_experts infer_dense infer_sparse benchmark summarize; do compile_source "$source"; done

for count in 8 32 128 512 2048; do
    if [ "$count" -gt "$MAX_EXPERTS" ]; then break; fi
    if ! run_scale "$count"; then break; fi
done

run_program summarize summarize "$RUN_DIR"
echo "$RUN_DIR"
