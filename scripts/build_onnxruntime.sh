#!/usr/bin/env bash
# Cross-builds the ONNX Runtime shared library for a target that Microsoft
# publishes no archive for, and packs it in the layout of the official ones:
#
#   onnxruntime-<target>-<version>/{include,lib}
#
# Usage: scripts/build_onnxruntime.sh <target> [jobs]
#
#   <target> is a cc_precompiler triple: x86_64-linux-musl, aarch64-linux-musl,
#   riscv64-linux-gnu or arm-linux-gnueabihf.
#
# This compiles all of ONNX Runtime, which takes a long time. To publish the
# result, add the checksum it prints to scripts/onnxruntime.sha256 and upload
# the archive to the onnxruntime-<version> release of this project.
#
# The compiler is a Nerves toolchain. Set NERVES_TOOLCHAIN to its directory, or
# leave it unset to use the newest matching one under ~/.nerves/artifacts.
# ONNXRUNTIME_VERSION picks the release (default: the one in the Makefile).
set -euo pipefail

target="${1:?target required}"
jobs="${2:-$(nproc)}"
root="$(cd "$(dirname "$0")/.." && pwd)"
version="${ONNXRUNTIME_VERSION:-$(sed -n 's/^ONNXRUNTIME_VERSION ?= //p' "$root/Makefile")}"

case "$target" in
  x86_64-linux-musl)   tuple="x86_64_nerves_linux_musl" ;;
  aarch64-linux-musl)  tuple="aarch64_nerves_linux_musl" ;;
  riscv64-linux-gnu)   tuple="riscv64_nerves_linux_gnu" ;;
  arm-linux-gnueabihf) tuple="armv7_nerves_linux_gnueabihf" ;;
  *)
    echo "No build recipe for $target" >&2
    exit 1
    ;;
esac

if [ -z "${NERVES_TOOLCHAIN:-}" ]; then
  NERVES_TOOLCHAIN="$(ls -d "$HOME"/.nerves/artifacts/nerves_toolchain_"$tuple"-linux_x86_64-* 2>/dev/null | sort -V | tail -1)"
fi

if [ ! -f "${NERVES_TOOLCHAIN:-}/toolchain.cmake" ]; then
  echo "No Nerves toolchain for $tuple. Set NERVES_TOOLCHAIN." >&2
  exit 1
fi

work="${ONNXRUNTIME_WORK_DIR:-$root/vendor}"
src="$work/onnxruntime-src-$version"
build="$work/onnxruntime-build/$version/$target"
name="onnxruntime-$target-$version"
out="$work/onnxruntime/$version"

if [ ! -d "$src" ]; then
  git clone --depth 1 --branch "v$version" https://github.com/microsoft/onnxruntime.git "$src"
fi

extra_flags=""
sysroot="$(ls -d "$NERVES_TOOLCHAIN"/*/sysroot)"

if [ "$target" = "riscv64-linux-gnu" ] && [ ! -f "$sysroot/usr/include/asm/hwprobe.h" ]; then
  extra_flags="-isystem $root/scripts/onnxruntime-shims/riscv64"
fi

# No telemetry: ONNX Runtime 1.32 turns it on by default. libstdc++ and libgcc
# go into the library, so it needs only libc at run time.
python3 "$src/tools/ci_build/build.py" \
  --build_dir "$build" \
  --config Release \
  --update --build \
  --build_shared_lib \
  --parallel "$jobs" \
  --skip_tests \
  --no_telemetry \
  --skip_submodule_sync \
  --allow_running_as_root \
  --compile_no_warning_as_error \
  --cmake_generator Ninja \
  --cmake_extra_defines \
    CMAKE_TOOLCHAIN_FILE="$NERVES_TOOLCHAIN/toolchain.cmake" \
    onnxruntime_BUILD_UNIT_TESTS=OFF \
    CMAKE_C_FLAGS="$extra_flags" \
    CMAKE_CXX_FLAGS="$extra_flags" \
    CMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc"

rm -rf "${out:?}/$name"
cmake --install "$build/Release" --prefix "$out/$name" --strip

# The official archives keep the headers directly under include/.
if [ -d "$out/$name/include/onnxruntime" ]; then
  mv "$out/$name/include/onnxruntime"/* "$out/$name/include/"
  rmdir "$out/$name/include/onnxruntime"
fi

[ -d "$out/$name/lib64" ] && mv "$out/$name/lib64" "$out/$name/lib"
rm -rf "$out/$name/bin" "$out/$name/lib/cmake" "$out/$name/lib/pkgconfig"

tar -czf "$out/$name.tgz" -C "$out" "$name"
(cd "$out" && sha256sum "$name.tgz")
