#!/bin/sh
# Puts an ONNX Runtime library, and the provider libraries that come with it,
# in a directory.
#
# Usage: scripts/fetch_onnxruntime.sh <version> <machine> <destination>
#
#   <machine> is what `cc -dumpmachine` prints, such as x86_64-linux-gnu or
#   aarch64-nerves-linux-gnu.
#
# ORT_VARIANT picks the library. mix.exs sets it from
# `config :bodge_onnx, :onnxruntime`:
#
#   cpu (default)   Microsoft's CPU archive for the machine. For a machine
#                   Microsoft has none for, an archive from the releases of
#                   this project, made by scripts/build_onnxruntime.sh.
#   cuda12, cuda13  Microsoft's GPU archive for x86_64 Linux.
#   url             The archive at ORT_URL, with the SHA-256 ORT_SHA256.
#   path            The libraries in ORT_LIB_DIR, or in its lib directory.
#   none            No library.
#
# Each download is checked against a checksum: ORT_SHA256, or the one in
# scripts/onnxruntime.sha256.
#
# With the cpu variant, a machine with no known archive is not an error: the
# NIF still builds, and the application has to name a library with
# `config :bodge_onnx, :library`.
set -eu

version="$1"
machine="$2"
dest="$3"
root="$(cd "$(dirname "$0")/.." && pwd)"
variant="${ORT_VARIANT:-cpu}"
official="https://github.com/microsoft/onnxruntime/releases/download/v$version"
ours="${BODGE_ONNX_RUNTIME_URL:-https://github.com/lawik/bodge_onnx/releases/download/onnxruntime-$version}"
# Not in the package directory, which may be shared or read-only.
cache="${BODGE_ONNX_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/bodge_onnx}"

case "$machine" in
  *darwin*) lib="libonnxruntime.dylib" ;;
  *)        lib="libonnxruntime.so" ;;
esac

# The build is up to date when this file names what is in the directory.
stamp="$dest/.onnxruntime"
wanted="$variant $version ${ORT_URL:-} ${ORT_SHA256:-} ${ORT_LIB_DIR:-}"

if [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$wanted" ]; then
  exit 0
fi

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

# Copies the library and its provider libraries from a directory. Real files,
# not the chain of version symlinks.
install_from() {
  if [ ! -f "$1/$lib" ]; then
    echo "bodge_onnx: no $lib in $1" >&2
    exit 1
  fi

  rm -f "$dest"/libonnxruntime*
  cp -L "$1/$lib" "$dest/$lib"

  for provider in "$1"/libonnxruntime_providers_*; do
    if [ -f "$provider" ]; then
      cp -L "$provider" "$dest/"
    fi
  done
}

# Downloads <url> to <file> unless it is there with the checksum <expected>.
download() {
  if [ -f "$2" ] && [ "$(sha256 "$2")" = "$3" ]; then
    return
  fi

  echo "bodge_onnx: downloading $1"
  curl --fail --location --silent --show-error "$1" --output "$2.part"

  actual="$(sha256 "$2.part")"

  if [ "$actual" != "$3" ]; then
    rm -f "$2.part"
    echo "bodge_onnx: checksum mismatch for $1" >&2
    echo "bodge_onnx:   expected $3" >&2
    echo "bodge_onnx:   got      $actual" >&2
    exit 1
  fi

  mv "$2.part" "$2"
}

# Unpacks an archive and installs the libraries in it.
install_archive() {
  unpacked="$cache/unpack.$$"
  rm -rf "$unpacked"
  mkdir -p "$unpacked"
  tar -xzf "$1" -C "$unpacked"

  found="$(find "$unpacked" -name "$lib" | head -n 1)"

  if [ -z "$found" ]; then
    rm -rf "$unpacked"
    echo "bodge_onnx: no $lib in $1" >&2
    exit 1
  fi

  install_from "$(dirname "$found")"
  rm -rf "$unpacked"
}

mkdir -p "$dest" "$cache"

asset=""
url=""

case "$variant" in
  none)
    rm -f "$dest"/libonnxruntime*
    printf '%s\n' "$wanted" > "$stamp"
    exit 0
    ;;
  path)
    dir="${ORT_LIB_DIR:?ORT_LIB_DIR is not set}"
    if [ -d "$dir/lib" ]; then dir="$dir/lib"; fi
    install_from "$dir"
    printf '%s\n' "$wanted" > "$stamp"
    exit 0
    ;;
  url)
    expected="${ORT_SHA256:?ORT_SHA256 is not set}"
    download "${ORT_URL:?ORT_URL is not set}" "$cache/$expected.tgz" "$expected"
    install_archive "$cache/$expected.tgz"
    printf '%s\n' "$wanted" > "$stamp"
    exit 0
    ;;
  cuda12 | cuda13)
    case "$machine" in
      x86_64*linux*gnu*) asset="onnxruntime-linux-x64-gpu_$variant-$version"; url="$official" ;;
      *)
        echo "bodge_onnx: Microsoft has no $variant build of ONNX Runtime for $machine." >&2
        echo "bodge_onnx: use \`config :bodge_onnx, onnxruntime: {:url, url, sha256}\` or {:path, dir}." >&2
        exit 1
        ;;
    esac
    ;;
  cpu)
    case "$machine" in
      x86_64*linux*musl*)   asset="onnxruntime-x86_64-linux-musl-$version"; url="$ours" ;;
      aarch64*linux*musl*)  asset="onnxruntime-aarch64-linux-musl-$version"; url="$ours" ;;
      riscv64*linux*gnu*)   asset="onnxruntime-riscv64-linux-gnu-$version"; url="$ours" ;;
      armv7*linux*gnueabihf*) asset="onnxruntime-arm-linux-gnueabihf-$version"; url="$ours" ;;
      x86_64*linux*gnu*)    asset="onnxruntime-linux-x64-$version"; url="$official" ;;
      aarch64*linux*gnu*)   asset="onnxruntime-linux-aarch64-$version"; url="$official" ;;
      arm64*darwin* | aarch64*darwin*) asset="onnxruntime-osx-arm64-$version"; url="$official" ;;
    esac
    ;;
  *)
    echo "bodge_onnx: unknown ONNX Runtime variant $variant" >&2
    exit 1
    ;;
esac

expected="$(sed -n "s/^\([0-9a-f]\{64\}\)  $asset\.tgz\$/\1/p" "$root/scripts/onnxruntime.sha256")"

if [ -z "$expected" ]; then
  if [ "$url" = "$official" ]; then
    echo "bodge_onnx: no checksum for $asset.tgz in scripts/onnxruntime.sha256" >&2
    exit 1
  fi

  echo "bodge_onnx: no ONNX Runtime $version build for $machine." >&2
  echo "bodge_onnx: set \`config :bodge_onnx, library: \"/path/to/libonnxruntime.so\"\` at run time." >&2
  rm -f "$dest"/libonnxruntime*
  printf '%s\n' "$wanted" > "$stamp"
  exit 0
fi

download "$url/$asset.tgz" "$cache/$asset.tgz" "$expected"
install_archive "$cache/$asset.tgz"
printf '%s\n' "$wanted" > "$stamp"
