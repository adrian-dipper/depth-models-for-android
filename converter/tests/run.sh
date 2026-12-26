#!/usr/bin/env bash
# Checks the scripts around the conversion, all at the same time. Needs the converter in build/, see build.sh.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python=$here/../../build/env/bin/python
logs=$here/../../build/logs
if [ ! -x "$python" ]; then
    echo "Build the models first: bash build.sh" >&2
    exit 1
fi
mkdir -p "$logs"
export PYTHONPATH=$here/.. PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=3
declare -A running=()
for test in "$here"/test_*; do
    name=$(basename "$test")
    case $name in
        *.sh) bash "$test" > "$logs/$name.log" 2>&1 & ;;
        *.py) "$python" "$test" > "$logs/$name.log" 2>&1 & ;;
    esac
    running[$name]=$!
done
failed=0
for name in "${!running[@]}"; do
    if wait "${running[$name]}"; then
        echo "ok      $name"
    else
        echo "FAILED  $name"
        sed 's/^/    /' "$logs/$name.log"
        failed=1
    fi
done
exit $failed
