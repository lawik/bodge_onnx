defmodule BodgeOnnxTest do
  use ExUnit.Case, async: true

  alias BodgeOnnx.TestModels

  @moduletag :tmp_dir

  @types [:u8, :u16, :u32, :u64, :s8, :s16, :s32, :s64, :f16, :bf16, :f32, :f64]

  defp load_identity(type, opts \\ []) do
    BodgeOnnx.load({:binary, TestModels.identity(Nx.Type.normalize!(type))}, opts)
  end

  describe "load/2" do
    test "loads a model from a path", %{tmp_dir: dir} do
      path = TestModels.write!(dir, "add.onnx", TestModels.add())
      model = BodgeOnnx.load(path)

      assert model.inputs == [
               %{name: "a", type: {:f, 32}, shape: [2]},
               %{name: "b", type: {:f, 32}, shape: [2]}
             ]

      assert model.outputs == [%{name: "sum", type: {:f, 32}, shape: [2]}]
    end

    test "loads a model from a binary" do
      model = BodgeOnnx.load({:binary, TestModels.add()})
      assert [%{name: "a"}, %{name: "b"}] = model.inputs
    end

    test "reports dynamic dimensions as nil" do
      model = load_identity(:f32)
      assert [%{name: "x", shape: [nil]}] = model.inputs
    end

    test "gives a fixed size to a named dimension" do
      model = load_identity(:f32, dimensions: %{"n" => 3})
      assert [%{name: "x", shape: [3]}] = model.inputs
    end

    test "reports a boolean tensor as u8" do
      model = BodgeOnnx.load({:binary, TestModels.identity(:bool)})
      assert [%{type: {:u, 8}}] = model.inputs
    end

    test "reports a string tensor without a type" do
      model = BodgeOnnx.load({:binary, TestModels.identity(:string)})
      assert [%{type: nil}] = model.outputs
    end

    test "takes the arguments of Ortex.load/3", %{tmp_dir: dir} do
      path = TestModels.write!(dir, "add.onnx", TestModels.add())
      assert %BodgeOnnx.Model{} = BodgeOnnx.load(path, [:cpu], 1)
    end

    test "takes session options" do
      model =
        load_identity(:f32,
          optimization_level: 0,
          intra_op_threads: 1,
          inter_op_threads: 1,
          execution_mode: :parallel,
          log_level: :error,
          config: %{"session.intra_op.allow_spinning" => "0"}
        )

      assert {output} = BodgeOnnx.run(model, Nx.tensor([1.0], type: :f32))
      assert Nx.to_flat_list(output) == [1.0]
    end

    test "writes the optimized model", %{tmp_dir: dir} do
      path = Path.join(dir, "optimized.onnx")
      BodgeOnnx.load({:binary, TestModels.add()}, optimized_model_path: path)

      model = BodgeOnnx.load(path)
      assert {sum} = BodgeOnnx.run(model, {Nx.tensor([1.0, 2.0]), Nx.tensor([3.0, 4.0])})
      assert Nx.to_flat_list(sum) == [4.0, 6.0]
    end

    test "inspects with the inputs and outputs" do
      model = BodgeOnnx.load({:binary, TestModels.add()})

      assert inspect(model) =~ ~s(inputs: [{"a", {:f, 32}, [2]}, {"b", {:f, 32}, [2]}])
      assert inspect(model) =~ ~s(outputs: [{"sum", {:f, 32}, [2]}])
    end

    test "raises for a file that does not exist" do
      assert_raise ArgumentError, ~r/no model file at/, fn ->
        BodgeOnnx.load("does_not_exist.onnx")
      end
    end

    test "raises for a file that is not a model" do
      assert_raise RuntimeError, ~r/protobuf/i, fn ->
        BodgeOnnx.load({:binary, "not a model"})
      end
    end

    test "raises for an unknown option" do
      assert_raise ArgumentError, fn -> BodgeOnnx.load({:binary, TestModels.add()}, bogus: 1) end
    end

    test "raises for an invalid option" do
      assert_raise ArgumentError, ~r/:optimization_level/, fn ->
        BodgeOnnx.load({:binary, TestModels.add()}, optimization_level: 9)
      end
    end

    test "raises for an execution provider that the library does not have" do
      assert_raise RuntimeError, fn ->
        BodgeOnnx.load({:binary, TestModels.add()}, execution_providers: ["NoSuchProvider"])
      end
    end
  end

  describe "run/3" do
    setup do
      %{model: BodgeOnnx.load({:binary, TestModels.add()})}
    end

    test "takes a tuple and returns a tuple", %{model: model} do
      assert {sum} = BodgeOnnx.run(model, {Nx.tensor([1.0, 2.0]), Nx.tensor([3.0, 4.0])})
      assert sum == Nx.tensor([4.0, 6.0], type: :f32)
    end

    test "takes a list", %{model: model} do
      assert {sum} = BodgeOnnx.run(model, [Nx.tensor([1.0, 2.0]), Nx.tensor([3.0, 4.0])])
      assert Nx.to_flat_list(sum) == [4.0, 6.0]
    end

    test "takes a map and returns a map", %{model: model} do
      inputs = %{"b" => Nx.tensor([3.0, 4.0]), "a" => Nx.tensor([1.0, 2.0])}

      assert %{"sum" => sum} = BodgeOnnx.run(model, inputs)
      assert Nx.to_flat_list(sum) == [4.0, 6.0]
    end

    test "takes a single tensor" do
      assert {output} = BodgeOnnx.run(load_identity(:s64), Nx.tensor([1, 2, 3], type: :s64))
      assert output == Nx.tensor([1, 2, 3], type: :s64)
    end

    test "returns only the requested outputs", %{model: model} do
      inputs = {Nx.tensor([1.0, 2.0]), Nx.tensor([3.0, 4.0])}
      assert {%Nx.Tensor{}} = BodgeOnnx.run(model, inputs, outputs: ["sum"])

      assert_raise ArgumentError, ~r/at least one output/, fn ->
        BodgeOnnx.run(model, inputs, outputs: [])
      end
    end

    test "returns tensors on the binary backend", %{model: model} do
      {sum} = BodgeOnnx.run(model, {Nx.tensor([1.0, 2.0]), Nx.tensor([3.0, 4.0])})
      assert %Nx.BinaryBackend{} = sum.data
    end

    for type <- @types do
      test "passes #{type} tensors through unchanged" do
        input = Nx.tensor([0, 1, 2, 100], type: unquote(type))
        assert {output} = BodgeOnnx.run(load_identity(unquote(type)), input)
        assert output == input
      end
    end

    test "takes u8 for a boolean input" do
      model =
        BodgeOnnx.load(
          {:binary, TestModels.node("Not", [{"x", :bool, [3]}], [{"y", :bool, [3]}])}
        )

      assert {output} = BodgeOnnx.run(model, Nx.tensor([1, 0, 1], type: :u8))
      assert output == Nx.tensor([0, 1, 0], type: :u8)
    end

    test "takes multi-dimensional tensors" do
      model =
        BodgeOnnx.load(
          {:binary,
           TestModels.node("Transpose", [{"x", {:s, 32}, [2, 3]}], [{"y", {:s, 32}, [3, 2]}])}
        )

      assert {output} = BodgeOnnx.run(model, Nx.iota({2, 3}, type: :s32))
      assert output == Nx.transpose(Nx.iota({2, 3}, type: :s32))
    end

    test "takes a scalar" do
      model =
        BodgeOnnx.load(
          {:binary, TestModels.node("Neg", [{"x", {:f, 32}, []}], [{"y", {:f, 32}, []}])}
        )

      assert {output} = BodgeOnnx.run(model, Nx.tensor(2.0, type: :f32))
      assert output == Nx.tensor(-2.0, type: :f32)
    end

    test "takes a tensor whose data does not start on an element boundary" do
      data = for value <- [1.0, 2.0, 3.0], into: <<0>>, do: <<value::float-64-native>>
      <<_::8, unaligned::binary>> = data
      input = Nx.from_binary(unaligned, :f64)

      assert {output} = BodgeOnnx.run(load_identity(:f64), input)
      assert Nx.to_flat_list(output) == [1.0, 2.0, 3.0]
    end

    test "returns outputs that outlive the model and the inputs" do
      outputs =
        for index <- 1..20 do
          model =
            BodgeOnnx.load(
              {:binary,
               TestModels.node("Neg", [{"x", {:f, 32}, ["n"]}], [{"y", {:f, 32}, ["n"]}])}
            )

          input = Nx.broadcast(Nx.tensor(index, type: :f32), {1000})
          {output} = BodgeOnnx.run(model, input)
          {index, output}
        end

      :erlang.garbage_collect()

      for {index, output} <- outputs do
        assert output == Nx.broadcast(Nx.tensor(-index, type: :f32), {1000})
      end
    end

    test "returns a copy of an input that the model passes through" do
      model = load_identity(:f32, optimization_level: 0)

      outputs =
        for index <- 1..20 do
          {output} = BodgeOnnx.run(model, Nx.broadcast(Nx.tensor(index, type: :f32), {1000}))
          {index, output}
        end

      :erlang.garbage_collect()

      for {index, output} <- outputs do
        assert output == Nx.broadcast(Nx.tensor(index, type: :f32), {1000})
      end
    end

    test "runs from many processes at once", %{model: model} do
      results =
        1..64
        |> Task.async_stream(fn index ->
          {sum} = BodgeOnnx.run(model, {Nx.tensor([index, 0.0]), Nx.tensor([1.0, 1.0])})
          Nx.to_flat_list(sum)
        end)
        |> Enum.map(fn {:ok, result} -> result end)

      assert results == for(index <- 1..64, do: [index + 1.0, 1.0])
    end

    test "raises for the wrong number of inputs", %{model: model} do
      assert_raise ArgumentError, ~r/the model has 2 inputs \(a, b\), got 1/, fn ->
        BodgeOnnx.run(model, Nx.tensor([1.0, 2.0]))
      end
    end

    test "raises for an unknown input name", %{model: model} do
      assert_raise ArgumentError, ~r/no input named "c"/, fn ->
        BodgeOnnx.run(model, %{"c" => Nx.tensor([1.0, 2.0])})
      end
    end

    test "raises for a missing input", %{model: model} do
      assert_raise RuntimeError, fn -> BodgeOnnx.run(model, %{"a" => Nx.tensor([1.0, 2.0])}) end
    end

    test "raises for an unknown output name", %{model: model} do
      assert_raise ArgumentError, ~r/no output named "nope"/, fn ->
        BodgeOnnx.run(model, {Nx.tensor([1.0, 2.0]), Nx.tensor([3.0, 4.0])}, outputs: ["nope"])
      end
    end

    test "raises for an input of the wrong type", %{model: model} do
      assert_raise RuntimeError, ~r/unexpected input data type/i, fn ->
        BodgeOnnx.run(model, {Nx.tensor([1, 2], type: :s32), Nx.tensor([3.0, 4.0])})
      end
    end

    test "raises for an input of the wrong shape", %{model: model} do
      assert_raise RuntimeError, ~r/invalid dimensions/i, fn ->
        BodgeOnnx.run(model, {Nx.tensor([1.0, 2.0, 3.0]), Nx.tensor([3.0, 4.0])})
      end
    end

    test "raises for a type ONNX Runtime does not have" do
      assert_raise ArgumentError, fn ->
        BodgeOnnx.run(load_identity(:f32), Nx.tensor([Complex.new(1, 2)]))
      end
    end

    test "raises for an output that is not a tensor of numbers" do
      model =
        BodgeOnnx.load(
          {:binary,
           TestModels.node("Cast", [{"x", {:s, 32}, [2]}], [{"y", :string, [2]}], [{"to", 8}])}
        )

      assert_raise RuntimeError, ~r/output y has an element type/, fn ->
        BodgeOnnx.run(model, Nx.tensor([1, 2], type: :s32))
      end
    end
  end

  describe "Nx.Serving" do
    test "runs a batch" do
      model = BodgeOnnx.load("models/tinymodel.onnx")
      serving = Nx.Serving.new(BodgeOnnx.Serving, model)

      batch =
        Nx.Batch.stack(
          for value <- 0..2 do
            {Nx.broadcast(Nx.tensor(value, type: :s32), {100}),
             Nx.broadcast(Nx.tensor(value, type: :f32), {100})}
          end
        )

      assert {%Nx.Tensor{shape: {3, 10}}, %Nx.Tensor{shape: {3, 10}}, %Nx.Tensor{shape: {3, 10}}} =
               Nx.Serving.run(serving, batch)
    end
  end

  describe "the library" do
    test "reports its version" do
      assert BodgeOnnx.library_version() =~ ~r/^\d+\.\d+\.\d+/
    end

    test "is in the priv directory by default" do
      assert BodgeOnnx.Library.path() =~ "libonnxruntime"
    end

    test "lists the devices of its execution providers" do
      assert Enum.any?(BodgeOnnx.provider_devices(), &(&1.type == :cpu))
    end

    test "raises for a provider library that does not exist" do
      assert_raise RuntimeError, fn ->
        BodgeOnnx.register_provider_library("nope", "/does/not/exist.so")
      end
    end
  end
end
