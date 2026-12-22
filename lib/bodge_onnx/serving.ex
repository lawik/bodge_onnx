defmodule BodgeOnnx.Serving do
  @moduledoc """
  An `Nx.Serving` that runs a `BodgeOnnx.Model`.

      model = BodgeOnnx.load("model.onnx")
      serving = Nx.Serving.new(BodgeOnnx.Serving, model)
      batch = Nx.Batch.stack([{Nx.broadcast(0.0, {3, 224, 224})}])
      {output} = Nx.Serving.run(serving, batch)

  The entries of a batch are tuples of tensors in the order of the model's
  inputs, and the result is a tuple of the model's outputs. The first
  dimension of each input of the model must be the batch dimension.
  """

  @behaviour Nx.Serving

  @impl true
  def init(_inline_or_process, model, [_defn_options]) do
    {:ok, model}
  end

  @impl true
  def handle_batch(batch, _partition, model) do
    inputs = Nx.Defn.jit_apply(&Function.identity/1, [batch])
    {:execute, fn -> {BodgeOnnx.run(model, inputs), :server_info} end, model}
  end
end
