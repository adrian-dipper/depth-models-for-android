#!/usr/bin/env bash
# Sets up Google's converter inside the work folder, and nothing outside of it. Usage: setup.sh <work folder>
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
work=$(realpath -m "$1")

uv_version=0.14.0
uv_sha256=5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9

if [ "$(uname -sm)" != "Linux x86_64" ]; then
    echo "The converter only runs on Linux with an Intel or AMD processor." >&2
    exit 1
fi

mkdir -p "$work"
# Two builds at the same time must not both write here.
exec 9> "$work/setup.lock"
flock 9

wanted=$(cat "$here/setup.sh" "$here/requirements.txt" | tr -d '\r' | sha256sum | cut -d ' ' -f 1)
if [ -f "$work/env/complete" ] && [ "$(cat "$work/env/complete")" = "$wanted" ]; then
    exit 0
fi

echo "Setting up the converter in $work. This takes about five minutes and is needed only once."
rm -rf "$work/env" "$work/bin"
mkdir -p "$work/bin"
archive=$work/uv.tar.gz
curl --fail --silent --show-error --location --retry 3 --output "$archive" \
    "https://github.com/astral-sh/uv/releases/download/$uv_version/uv-x86_64-unknown-linux-gnu.tar.gz"
if ! echo "$uv_sha256  $archive" | sha256sum --check --status; then
    echo "$archive is not the expected one" >&2
    rm -f "$archive"
    exit 1
fi
tar -xzf "$archive" -C "$work/bin" --strip-components 1
rm -f "$archive"

export UV_CACHE_DIR=$work/uv-cache UV_PYTHON_INSTALL_DIR=$work/python UV_LINK_MODE=copy UV_NO_CONFIG=1
"$work/bin/uv" venv --quiet --python 3.12 --python-preference only-managed "$work/env"
"$work/bin/uv" pip install --quiet --python "$work/env/bin/python" --only-binary :all: --require-hashes \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
    --requirement "$here/requirements.txt"
# The packages are in env now. The cache would only hold them a second time.
rm -rf "$work/uv-cache"
echo "$wanted" > "$work/env/complete"
