#!/usr/bin/env bash
# Fetches the original files of one model into <work folder>/sources/<model>. Refuses anything but the expected content.
# Usage: sources.sh <zipdepth|depth-anything-base> <work folder>
set -euo pipefail
model=$1
work=$(realpath -m "$2")
target=$work/sources/$model
mkdir -p "$target"
exec 9> "$target.lock"
flock 9

# code <address> <commit> [path ...]: the files of exactly this commit, or only some of them. A commit's name is made
# from its content, so git itself makes sure that it is the right one.
code() {
    local folder=$target/code address=$1 commit=$2
    shift 2
    if [ "$(cat "$folder/.git/complete" 2> /dev/null)" = "$commit" ]; then return; fi
    echo "Fetching $address at $commit"
    rm -rf "$folder"
    git init --quiet "$folder"
    git -C "$folder" config core.autocrlf false
    if [ $# -gt 0 ]; then git -C "$folder" sparse-checkout set --no-cone "$@"; fi
    git -C "$folder" remote add origin "$address"
    git -C "$folder" fetch --quiet --depth 1 --filter=blob:none origin "$commit"
    git -C "$folder" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
    echo "$commit" > "$folder/.git/complete"
}

# expect <file> <sha256>
expect() {
    if ! echo "$2  $1" | sha256sum --check --status; then
        echo "$1 is not the expected one" >&2
        exit 1
    fi
}

# download <address> <file> <sha256>: goes on where an interrupted download stopped. The file only gets its name when
# its content is the expected one.
download() {
    if [ -f "$2" ]; then return; fi
    mkdir -p "$(dirname "$2")"
    echo "Fetching $1"
    curl --fail --silent --show-error --location --retry 3 --continue-at - --output "$2.part" "$1"
    if ! echo "$3  $2.part" | sha256sum --check --status; then
        rm -f "$2.part"
        echo "$1 is not the expected file" >&2
        exit 1
    fi
    mv "$2.part" "$2"
}

case $model in
    zipdepth)
        code https://github.com/fabiotosi92/ZipDepth 91f3fd21e131641f51e8d35736d1958350180e3a
        expect "$target/code/checkpoints/zipdepth_base.pth" \
            a55910bb0b99c8c5e641cb9206e810b269690ad94e8a2ef08c827c4679391a65
        ;;
    depth-anything-base)
        code https://github.com/ByteDance-Seed/depth-anything-3 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4 /src/ /LICENSE
        weights=https://huggingface.co/depth-anything/DA3-BASE/resolve/f4a6c9b3c95e41c82048423d3493a81ec3fa810e
        download "$weights/config.json" "$target/weights/config.json" \
            5e34115ebc17bd2d8d43033c5f72e9446ac8833fd61d3fa160b7e67e0bb5b7b5
        download "$weights/model.safetensors" "$target/weights/model.safetensors" \
            e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5
        ;;
    *)
        echo "There is no model $model" >&2
        exit 1
        ;;
esac
