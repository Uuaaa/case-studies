#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
vendor="$root/vendor"
release=getfem-5.5
digest=0e042770b86152b09be4bfd0ee160b8d10d49c3f8a0b9b06d55f1ffaa1d30fc4
if [[ -f "$vendor/$release/src/getfem/getfem_models.h" ]]; then
  echo "$vendor/$release"
  exit 0
fi
stage=$(mktemp -d "$vendor/.prepare-XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
archive=${1:-"$stage/$release.tar.gz"}
if [[ $# == 0 ]]; then
  curl -fL --retry 2 "https://download-mirror.savannah.gnu.org/releases/getfem/stable/$release.tar.gz" -o "$archive"
fi
actual=$(sha256sum < "$archive")
[[ ${actual%% *} == "$digest" ]] || { echo "GetFEM source checksum mismatch" >&2; exit 1; }
tar xzf "$archive" -C "$stage"
mv -T "$stage/$release" "$vendor/$release"
