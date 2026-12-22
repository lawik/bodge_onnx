defmodule BodgeOnnx.Model do
  @moduledoc """
  A loaded ONNX model: an ONNX Runtime inference session.

  `inputs` and `outputs` describe the tensors of the model, in model order.
  Each is a map with:

    * `:name` - the name in the ONNX graph
    * `:type` - the Nx type, such as `{:f, 32}`. ONNX booleans are `{:u, 8}`.
      `nil` for a value that is not a tensor of numbers, such as a string
      tensor or a sequence.
    * `:shape` - a list of dimensions, with `nil` for a dimension that is only
      known when the model runs

  A model can be used from many processes at once.
  """

  @enforce_keys [:reference, :inputs, :outputs]
  defstruct [:reference, :inputs, :outputs]

  @type io :: %{name: String.t(), type: Nx.Type.t() | nil, shape: [non_neg_integer() | nil]}
  @type t :: %__MODULE__{reference: reference(), inputs: [io()], outputs: [io()]}

  @doc false
  def new(reference) do
    {inputs, outputs} = BodgeOnnx.Native.session_info(reference)

    %__MODULE__{
      reference: reference,
      inputs: Enum.map(inputs, &io/1),
      outputs: Enum.map(outputs, &io/1)
    }
  end

  defp io({name, type, shape}), do: %{name: name, type: type, shape: shape}
end

defimpl Inspect, for: BodgeOnnx.Model do
  import Inspect.Algebra

  def inspect(%BodgeOnnx.Model{inputs: inputs, outputs: outputs}, opts) do
    force_unfit(
      concat([
        "#BodgeOnnx.Model<",
        nest(concat([line(), "inputs: ", to_doc(Enum.map(inputs, &io/1), opts)]), 2),
        nest(concat([line(), "outputs: ", to_doc(Enum.map(outputs, &io/1), opts)]), 2),
        line(),
        ">"
      ])
    )
  end

  defp io(%{name: name, type: type, shape: shape}), do: {name, type, shape}
end
