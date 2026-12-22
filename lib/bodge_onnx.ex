defmodule BodgeOnnx do
  @moduledoc """
  Runs ONNX models with [ONNX Runtime](https://onnxruntime.ai), on `Nx` tensors.

      model = BodgeOnnx.load("model.onnx")
      {output} = BodgeOnnx.run(model, Nx.broadcast(0.0, {1, 3, 224, 224}))

  `load/2` returns a `BodgeOnnx.Model`, which lists the inputs and outputs of
  the model. `run/3` takes the inputs in model order, or by name:

      %{"logits" => logits} = BodgeOnnx.run(model, %{"pixel_values" => image})

  Inputs can be on any Nx backend. Outputs are `Nx.BinaryBackend` tensors that
  point at the memory ONNX Runtime wrote them to, so reading one copies
  nothing.

  The ONNX Runtime library is loaded when the first model loads. See
  `BodgeOnnx.Library` for how to use another build of it.
  """

  alias BodgeOnnx.Library
  alias BodgeOnnx.Model
  alias BodgeOnnx.Native

  @typedoc """
  An execution provider: a name, or a name with the provider's options.

  `:cpu` is the default provider and is always available as the last resort.
  `"CUDA"` and `"TensorRT"` need a GPU build of ONNX Runtime: see
  "Choosing the ONNX Runtime library" in the README.
  Any other name goes to ONNX Runtime as it is, such as `"XNNPACK"` or the
  name of a provider from `register_provider_library/2`.
  """
  @type execution_provider ::
          :cpu | String.t() | {String.t(), %{optional(String.t()) => String.t()} | keyword()}

  @log_levels %{verbose: 0, info: 1, warning: 2, error: 3, fatal: 4}

  @doc """
  Loads an ONNX model.

  `source` is the path of a model file, or `{:binary, data}` for a model that
  is already in memory.

  Loading a large model takes seconds. It runs on a dirty scheduler.

  ## Options

    * `:execution_providers` - the providers to try, in order of preference.
      See `t:execution_provider/0`. Defaults to `[:cpu]`.
    * `:optimization_level` - how much ONNX Runtime rewrites the graph: `0`
      (nothing), `1` (basic), `2` (extended) or `3` (everything, the default).
    * `:intra_op_threads` - the number of threads that run one operator.
      Defaults to one for each physical core.
    * `:inter_op_threads` - the number of threads that run operators side by
      side, for `execution_mode: :parallel`.
    * `:execution_mode` - `:sequential` (the default) or `:parallel`.
    * `:log_level` - the least severe messages ONNX Runtime writes to standard
      error: `:verbose`, `:info`, `:warning` (the default), `:error` or
      `:fatal`.
    * `:config` - a map of ONNX Runtime
      [session configuration entries](https://github.com/microsoft/onnxruntime/blob/main/include/onnxruntime/core/session/onnxruntime_session_options_config_keys.h),
      such as `%{"session.intra_op.allow_spinning" => "0"}`.
    * `:dimensions` - a map that gives a fixed size to named dynamic
      dimensions of the inputs, such as `%{"batch" => 1}`.
    * `:optimized_model_path` - a path to write the optimized model to. With
      the `.ort` extension it is written in the ORT format, which loads faster
      on a device.

  Raises when the model cannot be loaded.
  """
  @spec load(Path.t() | {:binary, binary()}, keyword()) :: Model.t()
  def load(source, opts \\ [])

  def load(source, opts) when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        execution_providers: [:cpu],
        optimization_level: 3,
        intra_op_threads: 0,
        inter_op_threads: 0,
        execution_mode: :sequential,
        log_level: :warning,
        config: %{},
        dimensions: %{},
        optimized_model_path: nil
      )

    {kind, data} = source(source)
    Library.load!()

    kind
    |> Native.create_session(
      data,
      Enum.map(opts[:execution_providers], &provider/1),
      optimization_level(opts[:optimization_level]),
      threads(opts, :intra_op_threads),
      threads(opts, :inter_op_threads),
      execution_mode(opts[:execution_mode]),
      log_level(opts[:log_level]),
      strings(opts[:config], :config),
      dimensions(opts[:dimensions]),
      opts[:optimized_model_path] && Path.expand(opts[:optimized_model_path])
    )
    |> Model.new()
  end

  @doc """
  Loads a model with the arguments of `Ortex.load/3`.

  The same as `load(path, execution_providers: ..., optimization_level: ...)`.
  """
  @spec load(Path.t(), [execution_provider()], 0..3) :: Model.t()
  def load(path, execution_providers, optimization_level)
      when is_list(execution_providers) and is_integer(optimization_level) do
    load(path, execution_providers: execution_providers, optimization_level: optimization_level)
  end

  @doc """
  Runs a model.

  `inputs` is one of:

    * a tensor, for a model with one input
    * a tuple or list of tensors, in the order of `model.inputs`
    * a map of input name to tensor

  A tuple of the outputs comes back, in the order of `model.outputs`. When
  the inputs are a map, the outputs are a map of output name to tensor.

  A `{:u, 8}` tensor is accepted for a boolean input, and boolean outputs are
  `{:u, 8}` tensors.

  ## Options

    * `:outputs` - the names of the outputs to compute, instead of all of
      them. Outputs that are not tensors of numbers cannot be read, so a model
      that has one needs this option.

  Many processes can run the same model at once. The call runs on a dirty CPU
  scheduler.
  """
  @spec run(Model.t(), Nx.Tensor.t() | tuple() | [Nx.Tensor.t()] | map(), keyword()) ::
          tuple() | %{String.t() => Nx.Tensor.t()}
  def run(%Model{} = model, inputs, opts \\ []) do
    opts = Keyword.validate!(opts, outputs: nil)
    output_names = output_names(model, opts[:outputs])

    outputs =
      model.reference
      |> Native.run(inputs(model, inputs), output_names)
      |> Enum.map(&tensor/1)

    if is_map(inputs) and not is_struct(inputs) do
      Map.new(Enum.zip(output_names, outputs))
    else
      List.to_tuple(outputs)
    end
  end

  @doc """
  Returns the version of the loaded ONNX Runtime library, loading it if needed.
  """
  @spec library_version() :: String.t()
  def library_version, do: Library.load!()

  @doc """
  Registers a plugin execution provider library under `name`.

  ONNX Runtime ships some execution providers as separate shared libraries
  that it loads on request. After this call, `name` can be given in the
  `:execution_providers` of `load/2`, and `provider_devices/0` lists the
  devices the provider found.
  """
  @spec register_provider_library(String.t(), Path.t()) :: :ok
  def register_provider_library(name, path) when is_binary(name) do
    Library.load!()
    {:ok} = Native.register_provider_library(name, Path.expand(path))
    :ok
  end

  @doc """
  Lists the devices that the available execution providers can run on.

  Each entry has the name of the provider, its vendor and the kind of device:
  `:cpu`, `:gpu`, `:npu` or `:unknown`.
  """
  @spec provider_devices() :: [%{provider: String.t(), vendor: String.t(), type: atom()}]
  def provider_devices do
    Library.load!()

    for {provider, vendor, type} <- Native.provider_devices() do
      %{provider: provider, vendor: vendor, type: device_type(type)}
    end
  end

  defp device_type("cpu"), do: :cpu
  defp device_type("gpu"), do: :gpu
  defp device_type("npu"), do: :npu
  defp device_type(_other), do: :unknown

  defp source({:binary, data}) when is_binary(data), do: {:binary, data}

  defp source(path) when is_binary(path) or is_list(path) do
    path = Path.expand(path)

    if not File.regular?(path) do
      raise ArgumentError, "no model file at #{path}"
    end

    {:path, path}
  end

  defp source(other) do
    raise ArgumentError,
          "expected the path of a model or {:binary, data}, got: #{inspect(other)}"
  end

  defp provider(:cpu), do: {"cpu", []}
  defp provider(name) when is_binary(name), do: {name, []}

  defp provider({name, options}) when is_binary(name),
    do: {name, strings(options, :execution_providers)}

  defp provider(other) do
    raise ArgumentError,
          "expected an execution provider to be :cpu, a name or {name, options}, " <>
            "got: #{inspect(other)}"
  end

  defp optimization_level(level) when level in 0..3, do: level

  defp optimization_level(other) do
    raise ArgumentError, "expected :optimization_level to be 0, 1, 2 or 3, got: #{inspect(other)}"
  end

  defp threads(opts, key) do
    case opts[key] do
      count when is_integer(count) and count >= 0 ->
        count

      other ->
        raise ArgumentError,
              "expected #{inspect(key)} to be a non-negative integer, got: #{inspect(other)}"
    end
  end

  defp execution_mode(:sequential), do: false
  defp execution_mode(:parallel), do: true

  defp execution_mode(other) do
    raise ArgumentError,
          "expected :execution_mode to be :sequential or :parallel, got: #{inspect(other)}"
  end

  defp log_level(level) when is_map_key(@log_levels, level), do: @log_levels[level]

  defp log_level(other) do
    raise ArgumentError,
          "expected :log_level to be one of #{inspect(Map.keys(@log_levels))}, " <>
            "got: #{inspect(other)}"
  end

  defp strings(entries, option) when is_map(entries) or is_list(entries) do
    Enum.map(entries, fn
      {key, value} when is_binary(value) or is_atom(value) or is_number(value) ->
        {to_string(key), to_string(value)}

      other ->
        raise ArgumentError,
              "expected the entries of #{inspect(option)} to be {key, value} pairs, " <>
                "got: #{inspect(other)}"
    end)
  end

  defp dimensions(dimensions) when is_map(dimensions) or is_list(dimensions) do
    Enum.map(dimensions, fn
      {name, size} when is_integer(size) and size > 0 ->
        {to_string(name), size}

      other ->
        raise ArgumentError,
              "expected the entries of :dimensions to be {name, size} pairs, " <>
                "got: #{inspect(other)}"
    end)
  end

  defp output_names(model, nil), do: Enum.map(model.outputs, & &1.name)

  defp output_names(_model, []) do
    raise ArgumentError, "expected :outputs to name at least one output"
  end

  defp output_names(model, names) when is_list(names) do
    known = MapSet.new(model.outputs, & &1.name)

    Enum.each(names, fn name ->
      if name not in known do
        raise ArgumentError,
              "the model has no output named #{inspect(name)}. " <>
                "Its outputs are #{inspect(MapSet.to_list(known))}"
      end
    end)

    names
  end

  defp inputs(model, %Nx.Tensor{} = tensor), do: inputs(model, [tensor])
  defp inputs(model, tensors) when is_tuple(tensors), do: inputs(model, Tuple.to_list(tensors))

  defp inputs(model, tensors) when is_list(tensors) do
    if length(tensors) != length(model.inputs) do
      raise ArgumentError,
            "the model has #{length(model.inputs)} inputs " <>
              "(#{Enum.map_join(model.inputs, ", ", & &1.name)}), got #{length(tensors)}"
    end

    Enum.zip_with(model.inputs, tensors, fn input, tensor -> input(input.name, tensor) end)
  end

  defp inputs(model, %{} = tensors) do
    known = MapSet.new(model.inputs, & &1.name)

    Enum.map(tensors, fn {name, tensor} ->
      name = to_string(name)

      if name not in known do
        raise ArgumentError,
              "the model has no input named #{inspect(name)}. " <>
                "Its inputs are #{inspect(MapSet.to_list(known))}"
      end

      input(name, tensor)
    end)
  end

  defp input(name, tensor) do
    tensor = Nx.to_tensor(tensor)
    {name, Nx.to_binary(tensor), Tuple.to_list(Nx.shape(tensor)), Nx.type(tensor)}
  end

  defp tensor({data, shape, type}) do
    data
    |> Nx.from_binary(type, backend: Nx.BinaryBackend)
    |> Nx.reshape(List.to_tuple(shape))
  end
end
