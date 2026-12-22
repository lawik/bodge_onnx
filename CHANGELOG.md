# Changelog

## Unreleased

- Adds `config :bodge_onnx, :onnxruntime` to pick the ONNX Runtime library at
  compile time: Microsoft's CUDA builds, an archive by URL, a directory, or
  none.
- Registers the CUDA and TensorRT execution providers by name.
- A checkout always builds from source, also when it has a `checksum.exs`.

## 0.1.0

First release, forked from onnxruntime-elixir 0.1.0.

- Loads the ONNX Runtime library at run time, so it can be replaced without
  rebuilding the NIF.
- Bundles ONNX Runtime 1.32.0 and checks its download against a checksum.
- Turns off the telemetry of ONNX Runtime, which its official builds have on.
- Reads inputs in place and returns outputs without copying them.
- Loads models on a dirty scheduler, from a path or a binary.
- Adds session options, execution providers by name, plugin provider
  libraries, named inputs and outputs, and output selection.
- Returns `Nx.BinaryBackend` tensors. The storage-only backend is gone.
- Keeps the messages of ONNX Runtime errors.
- Compiles from source on targets that have no precompiled build.
