#!/usr/bin/env bash
# Builds the depth models for Android into dist/. Runs in Linux, or in WSL on Windows. See README.md.
# Usage: build.sh [model ...]    All models without a name. dist/ then holds exactly the ones that were named.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
known=(zipdepth depth-anything-3-small depth-anything-3-base)

models=("$@")
if [ $# -eq 0 ]; then models=("${known[@]}"); fi
for model in "${models[@]}"; do
    if [[ " ${known[*]} " != *" $model "* ]]; then
        echo "There is no model $model. There are: ${known[*]}" >&2
        exit 1
    fi
done

work=$here/build
logs=$work/logs
mkdir -p "$logs" "$work/models"

# start <name> <command ...>: runs it next to the others, with a log of its own.
declare -A running=()
start() {
    local name=$1
    shift
    "$@" > "$logs/$name.log" 2>&1 &
    running[$name]=$!
}
# Waits for all of them. If one failed, says why and ends.
finish() {
    local name failed=0
    for name in "${!running[@]}"; do
        if wait "${running[$name]}"; then
            echo "  $name: done"
        else
            failed=1
            echo "  $name: failed. The end of $logs/$name.log:" >&2
            tail -n 5 "$logs/$name.log" | sed 's/^/    /' >&2
        fi
    done
    running=()
    if [ $failed -ne 0 ]; then exit 1; fi
}
trap 'kill $(jobs -p) 2> /dev/null || true' EXIT

echo "Getting the converter and the original models. The first time this takes several minutes."
start setup bash "$here/converter/setup.sh" "$work"
for model in "${models[@]}"; do start "sources-$model" bash "$here/converter/sources.sh" "$model" "$work"; done
finish

# All three together need about 7 GB of memory.
free=$(awk '/^MemAvailable/ { print int($2 / 1000000) }' /proc/meminfo)
echo "Converting, one to two minutes for each model"
for model in "${models[@]}"; do
    start "$model" bash "$here/converter/convert.sh" "$model" "$work/models/$model.tflite" "$work"
    if [ "$free" -lt 8 ]; then finish; fi
done
finish

echo "Putting dist together"
rm -rf "$work/dist.new" "$work/dist.old"
export TF_CPP_MIN_LOG_LEVEL=3 PYTHONDONTWRITEBYTECODE=1
start dist "$work/env/bin/python" "$here/converter/make_dist.py" \
    "$work" "$work/models" "$(tr -d '\r\n' < "$here/VERSION")" "$work/dist.new" "${models[@]}"
finish
# Replaced only now, so that a build that fails leaves the previous one as it was.
if [ -e "$here/dist" ]; then mv "$here/dist" "$work/dist.old"; fi
mv "$work/dist.new" "$here/dist"
rm -rf "$work/dist.old"
echo "Finished: $here/dist"
for model in "${models[@]}"; do echo "  $model: $(sed -n 's/^Finished file: //p' "$logs/$model.log")"; done
