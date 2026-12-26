#!/usr/bin/env bash
# Prints the release notes for <version>: the body of its section in CHANGELOG.md. Fails if there is
# no "## [<version>] - YYYY-MM-DD" heading or nothing below it.
#
#   bash scripts/check-changelog.sh 0.1.0
#
# Run from the repository root. Used by release.yml, both as a check and for the text of the release.
set -u

version="${1:-}"
if ! printf '%s' "$version" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+$'; then
  echo "usage: $0 <x.y.z>   (got: '$version')" >&2
  exit 2
fi

if ! grep -qE "^## \[${version//./\\.}\] - [0-9]{4}-[0-9]{2}-[0-9]{2}[[:space:]]*$" CHANGELOG.md; then
  echo "::error::CHANGELOG.md has no '## [$version] - YYYY-MM-DD' heading." >&2
  exit 1
fi

notes="$(awk -v head="## [$version]" '
  index($0, head) == 1 { inside = 1; next }
  /^## [[]/            { inside = 0 }
  inside               { print }
' CHANGELOG.md | sed '/./,$!d')"

if ! printf '%s' "$notes" | grep -q '[^[:space:]]'; then
  echo "::error::The section for $version in CHANGELOG.md is empty." >&2
  exit 1
fi
printf '%s\n' "$notes"
