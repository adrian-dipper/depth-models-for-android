#!/usr/bin/env bash
# Checks what build.sh does around the conversion, with stand-ins for everything slow. Takes a few seconds.
set -uo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT
copy="$folder/a folder with spaces"
mkdir -p "$copy/converter"
cp "$root/build.sh" "$root/VERSION" "$copy/"

cat > "$copy/converter/setup.sh" <<'STUB'
mkdir -p "$1/env/bin"; ln -sf "$(command -v python3)" "$1/env/bin/python"
STUB
echo 'true' > "$copy/converter/sources.sh"
cat > "$copy/converter/convert.sh" <<'STUB'
if [ "${FAILS:-}" = "$1" ]; then echo "a reason"; exit 1; fi
echo "$1" > "$2"; echo "Finished file: small"
STUB
cat > "$copy/converter/make_dist.py" <<'STUB'
import os, shutil, sys
work, converted, version, output, *ids = sys.argv[1:]
os.makedirs(output)
for i in ids:
    shutil.copyfile(f"{converted}/{i}.tflite", f"{output}/{i}-{version}.tflite")
if os.environ.get("DIST_FAILS"):
    sys.exit("a reason")
STUB

problems=0
check() { # <what must hold> <command ...>
    local what=$1
    shift
    if "$@"; then echo "ok    $what"; else echo "NOT   $what"; problems=$((problems + 1)); fi
}
build() { bash "$copy/build.sh" "$@" > "$folder/output" 2>&1; }
fails() { ! "$@"; }
holds() { [ "$(ls "$copy/dist" 2> /dev/null | tr '\n' ' ')" = "$1" ]; }
says() { grep -q "$1" "$folder/output"; }
all="depth-anything-3-base-0.1.0.tflite depth-anything-3-small-0.1.0.tflite zipdepth-0.1.0.tflite "
all=${all//0.1.0/$(tr -d '\r\n' < "$root/VERSION")}
one=${all##*small-}
one="zipdepth-${one#*zipdepth-}"

check "an unknown model is refused" fails build zipdepth nonsense
check "and named" says "There is no model nonsense"
check "and nothing is built" holds ""
check "without a name, all models are built, in a folder with spaces" build
check "dist holds all of them" holds "$all"
FAILS=depth-anything-3-small check "a failed conversion fails the build" fails build
check "its reason is shown" says "a reason"
check "dist is still complete" holds "$all"
DIST_FAILS=1 check "a failure while putting dist together fails the build" fails build zipdepth
check "dist is still complete" holds "$all"
check "one model can be built alone" build zipdepth
check "dist holds only that one" holds "$one"
[ "$problems" -eq 0 ]
