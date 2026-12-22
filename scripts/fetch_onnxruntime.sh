#!/bin/sh
# Puts the ONNX Runtime library for a compiler target in a directory.
#
# Usage: scripts/fetch_onnxruntime.sh <version> <machine> <destination>
#
#   <machine> is what `cc -dumpmachine` prints, such as x86_64-linux-gnu or
#   aarch64-nerves-linux-gnu.
#
# Microsoft publishes archives for glibc Linux on x86_64 and aarch64 and for
# macOS on Apple silicon. For other targets, scripts/build_onnxruntime.sh makes
# an archive that can go in the releases of this project. Each download is checked against
# scripts/onnxruntime.sha256.
#
# A target with no known archive is not an error: the NIF still builds, and the
# application has to name a library with `config :bodge_onnx, :library`.
set -eu

version="$1"
machine="$2"
dest="$3"
root="$(cd "$(dirname "$0")/.." && pwd)"
official="https://github.com/microsoft/onnxruntime/releases/download/v$version"
ours="${BODGE_ONNX_RUNTIME_URL:-https://github.com/lawik/bodge_onnx/releases/download/onnxruntime-$version}"
lib="libonnxruntime.so"
asset=""
url=""

case "$machine" in
  x86_64*linux*musl*)   asset="onnxruntime-x86_64-linux-musl-$version"; url="$ours" ;;
  aarch64*linux*musl*)  asset="onnxruntime-aarch64-linux-musl-$version"; url="$ours" ;;
  riscv64*linux*gnu*)   asset="onnxruntime-riscv64-linux-gnu-$version"; url="$ours" ;;
  armv7*linux*gnueabihf*) asset="onnxruntime-arm-linux-gnueabihf-$version"; url="$ours" ;;
  x86_64*linux*gnu*)    asset="onnxruntime-linux-x64-$version"; url="$official" ;;
  aarch64*linux*gnu*)   asset="onnxruntime-linux-aarch64-$version"; url="$official" ;;
  arm64*darwin* | aarch64*darwin*)
    asset="onnxruntime-osx-arm64-$version"; url="$official"; lib="libonnxruntime.dylib" ;;
esac

# Not in the package directory, which may be shared or read-only.
cache="${BODGE_ONNX_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/bodge_onnx}"
archive="$cache/$asset.tgz"
expected="$(sed -n "s/^\([0-9a-f]\{64\}\)  $asset\.tgz\$/\1/p" "$root/scripts/onnxruntime.sha256")"

if [ -z "$expected" ]; then
  if [ "$url" = "$official" ]; then
    echo "bodge_onnx: no checksum for $asset.tgz in scripts/onnxruntime.sha256" >&2
    exit 1
  fi

  echo "bodge_onnx: no ONNX Runtime $version build for $machine." >&2
  echo "bodge_onnx: set \`config :bodge_onnx, library: \"/path/to/libonnxruntime.so\"\` at run time." >&2
  exit 0
fi

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

mkdir -p "$cache"

if [ ! -f "$archive" ] || [ "$(sha256 "$archive")" != "$expected" ]; then
  echo "bodge_onnx: downloading $url/$asset.tgz"
  curl --fail --location --silent --show-error "$url/$asset.tgz" --output "$archive.part"

  actual="$(sha256 "$archive.part")"

  if [ "$actual" != "$expected" ]; then
    rm -f "$archive.part"
    echo "bodge_onnx: checksum mismatch for $asset.tgz" >&2
    echo "bodge_onnx:   expected $expected" >&2
    echo "bodge_onnx:   got      $actual" >&2
    exit 1
  fi

  mv "$archive.part" "$archive"
fi

rm -rf "$cache/$asset"
tar -xzf "$archive" -C "$cache"

# One real file, not the chain of version symlinks.
cp -L "$cache/$asset/lib/$lib" "$dest/$lib"

if [ -f "$cache/$asset/lib/libonnxruntime_providers_shared.so" ]; then
  cp -L "$cache/$asset/lib/libonnxruntime_providers_shared.so" "$dest/"
fi

rm -rf "$cache/$asset"
