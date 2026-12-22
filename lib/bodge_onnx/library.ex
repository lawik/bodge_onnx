defmodule BodgeOnnx.Library do
  @moduledoc """
  The ONNX Runtime shared library that the NIF loads.

  The NIF is not linked against ONNX Runtime. It opens the library the first
  time a model is loaded, from the first of these that is set:

    * `config :bodge_onnx, library: "/path/to/libonnxruntime.so"`
    * the `BODGE_ONNX_LIBRARY` environment variable
    * the library in the `priv` directory of `:bodge_onnx`. The precompiled
      builds include Microsoft's CPU build. `config :bodge_onnx, :onnxruntime`
      puts another one there at compile time: see the README.

  This lets one build of the NIF run against another ONNX Runtime: a build
  with a GPU or NPU execution provider, a vendor's build, or the one that the
  system packages. The library must be at least as new as the headers the NIF
  was built with (ONNX Runtime #{File.read!(Path.join(__DIR__, "../../c_src/onnxruntime/ONNXRUNTIME_VERSION.txt")) |> String.trim()} for the precompiled builds).

  Only one library can be loaded in a VM, and it stays loaded.

  ## Telemetry

  Microsoft's builds of ONNX Runtime, which the precompiled packages include,
  send usage events to Microsoft and create a persistent device identifier
  unless told not to. This package turns that off before it loads the library.
  To allow it:

      config :bodge_onnx, telemetry: true
  """

  @external_resource Path.join(__DIR__, "../../c_src/onnxruntime/ONNXRUNTIME_VERSION.txt")
  @key {__MODULE__, :version}

  @doc """
  Returns the path of the library that `load!/0` opens.

  Returns `nil` when none is configured and `priv` holds none.
  """
  @spec path() :: String.t() | nil
  def path do
    Application.get_env(:bodge_onnx, :library) ||
      System.get_env("BODGE_ONNX_LIBRARY") ||
      bundled()
  end

  @doc """
  Loads the library, if it is not loaded yet, and returns its version.

  `BodgeOnnx.load/2` calls this. Call it yourself to fail early, for example
  when the application starts.
  """
  @spec load!() :: String.t()
  def load! do
    case :persistent_term.get(@key, nil) do
      nil ->
        path = path() || raise ArgumentError, missing_message()
        version = BodgeOnnx.Native.load_library(Path.expand(path), telemetry?())
        :persistent_term.put(@key, version)
        version

      version ->
        version
    end
  end

  defp telemetry?, do: Application.get_env(:bodge_onnx, :telemetry, false) == true

  defp bundled do
    priv = :code.priv_dir(:bodge_onnx)

    Enum.find_value(["libonnxruntime.so", "libonnxruntime.dylib"], fn name ->
      path = Path.join(priv, name)
      if File.exists?(path), do: path
    end)
  end

  defp missing_message do
    """
    no ONNX Runtime library to load. This build of :bodge_onnx has none in its \
    priv directory, which means there is no ONNX Runtime build for this target. \
    Name one with:

        config :bodge_onnx, library: "/path/to/libonnxruntime.so"
    """
  end
end
