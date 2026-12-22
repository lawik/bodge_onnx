defmodule BodgeOnnx.TestModels do
  @moduledoc false
  # Builds small ONNX models, encoded by hand so the tests need no ONNX tooling.

  import Bitwise

  @elem_types %{
    {:f, 32} => 1,
    {:u, 8} => 2,
    {:s, 8} => 3,
    {:u, 16} => 4,
    {:s, 16} => 5,
    {:s, 32} => 6,
    {:s, 64} => 7,
    :string => 8,
    :bool => 9,
    {:f, 16} => 10,
    {:f, 64} => 11,
    {:u, 32} => 12,
    {:u, 64} => 13,
    {:bf, 16} => 16
  }

  @doc """
  A model with one node.

  `inputs` and `outputs` are `{name, type, dims}`, where a dimension is an
  integer or the name of a dynamic dimension. `attributes` is a list of
  `{name, integer}`.
  """
  def node(op, inputs, outputs, attributes \\ []) do
    node =
      message([
        Enum.map(inputs, fn {name, _type, _dims} -> field_bytes(1, name) end),
        Enum.map(outputs, fn {name, _type, _dims} -> field_bytes(2, name) end),
        field_bytes(4, op),
        Enum.map(attributes, fn {name, value} ->
          field_bytes(
            5,
            message([field_bytes(1, name), field_varint(3, value), field_varint(20, 2)])
          )
        end)
      ])

    graph =
      message([
        field_bytes(1, node),
        field_bytes(2, "graph"),
        Enum.map(inputs, &field_bytes(11, value_info(&1))),
        Enum.map(outputs, &field_bytes(12, value_info(&1)))
      ])

    message([
      field_varint(1, 8),
      field_bytes(2, "bodge_onnx"),
      field_bytes(7, graph),
      field_bytes(8, message([field_varint(2, 17)]))
    ])
  end

  @doc "y = x, for a tensor of `type` with one dynamic dimension."
  def identity(type), do: node("Identity", [{"x", type, ["n"]}], [{"y", type, ["n"]}])

  @doc "sum = a + b, for f32 tensors of shape {2}."
  def add do
    node("Add", [{"a", {:f, 32}, [2]}, {"b", {:f, 32}, [2]}], [{"sum", {:f, 32}, [2]}])
  end

  @doc "Writes `model` to a file in `dir` and returns its path."
  def write!(dir, name, model) do
    path = Path.join(dir, name)
    File.write!(path, model)
    path
  end

  defp value_info({name, type, dims}) do
    shape = message(Enum.map(dims, &field_bytes(1, dimension(&1))))

    tensor =
      message([field_varint(1, Map.fetch!(@elem_types, type)), field_bytes(2, shape)])

    message([field_bytes(1, name), field_bytes(2, message([field_bytes(1, tensor)]))])
  end

  defp dimension(size) when is_integer(size), do: message([field_varint(1, size)])
  defp dimension(name) when is_binary(name), do: message([field_bytes(2, name)])

  defp message(fields), do: IO.iodata_to_binary(fields)
  defp field_varint(field, value), do: [varint(field <<< 3), varint(value)]
  defp field_bytes(field, value), do: [varint((field <<< 3) + 2), varint(byte_size(value)), value]

  defp varint(value) when value < 128, do: <<value>>
  defp varint(value), do: <<(value &&& 0x7F) + 0x80>> <> varint(value >>> 7)
end
