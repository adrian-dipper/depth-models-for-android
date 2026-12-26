#!/usr/bin/env bash
# Makes one model file for Android from the authors' original. See README.md.
# Usage: convert.sh <model> <output file> <work folder>
set -euo pipefail
if [ $# -ne 3 ]; then
    echo "Usage: convert.sh <model> <output file> <work folder>" >&2
    exit 1
fi
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
model=$1
output=$(realpath -m "$2")
work=$(realpath -m "$3")
mkdir -p "$work" "$(dirname "$output")"

bash "$here/setup.sh" "$work"
bash "$here/sources.sh" "$model" "$work"

# Everything is there now, so nothing should want to look something up on the internet.
export HF_HUB_OFFLINE=1 TF_CPP_MIN_LOG_LEVEL=3 PYTHONDONTWRITEBYTECODE=1
python=$work/env/bin/python
sources=$work/sources/$model
echo "Converting $model"
case $model in
    zipdepth) exec "$python" "$here/convert_zipdepth.py" "$sources/code" "$here/raccoon.png" "$output" ;;
    depth-anything-3-*)
        exec "$python" "$here/convert_depth_anything.py" "$model" "$sources/code" "$sources/weights" \
            "$here/raccoon.png" "$output" ;;
esac
