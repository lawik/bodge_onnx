defmodule BodgeOnnx.Native do
  @moduledoc false

  @on_load :load_nif

  def load_nif do
    path = :filename.join(:code.priv_dir(:bodge_onnx), ~c"bodge_onnx")
    :erlang.load_nif(path, 0)
  end

  def load_library(_path, _telemetry), do: :erlang.nif_error(:nif_not_loaded)
  def register_provider_library(_name, _path), do: :erlang.nif_error(:nif_not_loaded)
  def provider_devices, do: :erlang.nif_error(:nif_not_loaded)

  def create_session(
        _source_kind,
        _source,
        _providers,
        _optimization_level,
        _intra_op_threads,
        _inter_op_threads,
        _parallel,
        _log_level,
        _config_entries,
        _dimensions,
        _optimized_model_path
      ),
      do: :erlang.nif_error(:nif_not_loaded)

  def session_info(_session), do: :erlang.nif_error(:nif_not_loaded)
  def run(_session, _inputs, _output_names), do: :erlang.nif_error(:nif_not_loaded)
end
