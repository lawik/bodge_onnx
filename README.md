# BodgeOnnx

Runs ONNX models with [ONNX Runtime](https://onnxruntime.ai) on `Nx` tensors,
with precompiled builds that work on Nerves.

A fork of [onnxruntime-elixir](https://github.com/fishtreesugar/onnxruntime-elixir).

```elixir
model = BodgeOnnx.load("model.onnx")
{output} = BodgeOnnx.run(model, Nx.broadcast(0.0, {1, 3, 224, 224}))
```

Inputs and outputs can also go by name:

```elixir
%{"logits" => logits} = BodgeOnnx.run(model, %{"pixel_values" => image})
```

`BodgeOnnx.load/2` takes the ONNX Runtime session options, such as execution
providers and thread counts. `BodgeOnnx.Serving` runs a model in an
`Nx.Serving`.

## Installation

```elixir
def deps do
  [
    {:bodge_onnx, "~> 0.1.0"}
  ]
end
```

## Targets

| Target | NIF | ONNX Runtime library |
|---|---|---|
| Linux x86_64 (glibc) | precompiled | included |
| Linux aarch64 (glibc), which covers the 64-bit Nerves systems | precompiled | included |
| macOS on Apple silicon | precompiled | included |
| Everything else, such as `riscv64` and `x86_64` Nerves (musl) | built from source | bring your own |

On a target in the last row the package compiles, but `BodgeOnnx.load/2` raises
until you name a library:

```elixir
config :bodge_onnx, library: "/path/to/libonnxruntime.so"
```

`scripts/build_onnxruntime.sh` in the repository cross-compiles one with a
Nerves toolchain. Its archive works with `onnxruntime: {:url, url, sha256}`.

## Choosing the ONNX Runtime library

By default the package comes with Microsoft's CPU build. To get another one at
compile time, set this in the configuration of your project:

```elixir
# Microsoft's GPU build for x86_64 Linux, with the CUDA and TensorRT providers.
config :bodge_onnx, onnxruntime: :cuda12   # or :cuda13

# Any archive that has a libonnxruntime.so in it, checked against its SHA-256.
config :bodge_onnx, onnxruntime: {:url, "https://example.com/onnxruntime.tgz", "3f2a..."}

# A directory that has the library, or a lib directory with it.
config :bodge_onnx, onnxruntime: {:path, "/opt/onnxruntime"}

# No library: name one at run time, as described below.
config :bodge_onnx, onnxruntime: :none
```

Then run `mix deps.compile bodge_onnx --force`. Any value but the default
compiles the NIF on your machine, which needs a C++17 compiler and takes a few
seconds. The library and the provider libraries next to it are copied to the
`priv` directory of `:bodge_onnx`, so they are part of a release.

With a GPU build, name the provider when you load a model:

```elixir
model = BodgeOnnx.load("model.onnx", execution_providers: ["CUDA", :cpu])
model = BodgeOnnx.load("model.onnx", execution_providers: [{"CUDA", %{"device_id" => "1"}}])
```

The GPU builds do not include CUDA, cuDNN or TensorRT. Those have to be
installed where the dynamic linker finds them, in the versions that the
[ONNX Runtime documentation](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
lists. The CUDA provider library is about 640 MB.

## Using another ONNX Runtime at run time

The NIF opens the library at run time and is not linked against it. The same
setting therefore selects a build with other execution providers, such as one
from a chip vendor. It must be ONNX Runtime 1.32 or newer, because the NIF asks
for that version of the API. To use an older one, build the NIF against its
headers with `BODGE_ONNX_BUILD=1` and `ORT_INCLUDE_DIR`.

See `BodgeOnnx.Library`.

## Telemetry

Microsoft's builds of ONNX Runtime 1.32, which the precompiled packages
include, send usage events to Microsoft and create a persistent device
identifier by default. BodgeOnnx turns that off before it loads the library.
Allow it with `config :bodge_onnx, telemetry: true`.

## Releasing

1. Set the version in `mix.exs`, add it to `CHANGELOG.md`, commit, and push a
   `v<version>` tag. The `precompile` workflow uploads the builds to a GitHub
   release.
2. Run `mix elixir_make.checksum --all` to write `checksum.exs`.
3. Run `mix hex.publish`. Without `checksum.exs` in the package, every user
   compiles from source.

## License

MIT, as upstream. ONNX Runtime is MIT licensed by Microsoft.
