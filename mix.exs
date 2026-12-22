defmodule BodgeOnnx.MixProject do
  use Mix.Project

  @app :bodge_onnx
  @version "0.2.0"
  @source_url "https://github.com/lawik/bodge_onnx"

  def project do
    [
      app: @app,
      version: @version,
      elixir: "~> 1.15",
      start_permanent: Mix.env() == :prod,
      elixirc_paths: elixirc_paths(Mix.env()),
      compilers: [:elixir_make] ++ Mix.compilers(),
      make_clean: ["clean"],
      make_env: &make_env/0,
      make_precompiler: {:nif, CCPrecompiler},
      make_force_build: force_build?(),
      make_precompiler_url: "#{@source_url}/releases/download/v#{@version}/@{artefact_filename}",
      make_precompiler_filename: "bodge_onnx",
      make_precompiler_priv_paths: ["bodge_onnx.so", "libonnxruntime*"],
      make_precompiler_nif_versions: [versions: ["2.17"]],
      cc_precompiler: cc_precompiler(),
      name: "BodgeOnnx",
      description:
        "ONNX Runtime bindings for Nx, with precompiled builds for Nerves targets. " <>
          "A fork of onnxruntime.",
      source_url: @source_url,
      docs: docs(),
      package: package(),
      deps: deps()
    ]
  end

  def application do
    [
      extra_applications: [:logger]
    ]
  end

  defp elixirc_paths(:test), do: ["lib", "test/support"]
  defp elixirc_paths(_env), do: ["lib"]

  # Only the Hex package uses the precompiled builds: a checkout builds, also
  # when it has the checksum.exs of a release in the making.
  # The precompiled builds hold the CPU library, so any other one is a build.
  defp force_build? do
    System.get_env("BODGE_ONNX_BUILD") in ["1", "true"] or
      Application.get_env(:bodge_onnx, :onnxruntime, :cpu) != :cpu or
      not File.exists?(Path.join(__DIR__, "checksum.exs")) or
      File.exists?(Path.join(__DIR__, ".git"))
  end

  defp make_env do
    Map.put(onnxruntime_env(), "FINE_INCLUDE_DIR", Fine.include_dir())
  end

  # `config :bodge_onnx, :onnxruntime` picks the ONNX Runtime library to put
  # in priv. See the README.
  defp onnxruntime_env do
    case Application.get_env(:bodge_onnx, :onnxruntime, :cpu) do
      variant when variant in [:cpu, :cuda12, :cuda13, :none] ->
        %{"ORT_VARIANT" => Atom.to_string(variant)}

      {:path, dir} when is_binary(dir) ->
        %{"ORT_VARIANT" => "path", "ORT_LIB_DIR" => Path.expand(dir)}

      {:url, url, sha256} when is_binary(url) and is_binary(sha256) ->
        %{"ORT_VARIANT" => "url", "ORT_URL" => url, "ORT_SHA256" => String.downcase(sha256)}

      other ->
        Mix.raise("""
        invalid `config :bodge_onnx, :onnxruntime`: #{inspect(other)}

        Expected :cpu, :cuda12, :cuda13, :none, {:path, dir} or {:url, url, sha256}.
        """)
    end
  end

  # The targets that have a precompiled build. Each archive holds the NIF and
  # the ONNX Runtime library it loads. aarch64-linux-gnu covers the 64-bit
  # Nerves systems.
  #
  # Do not set :only_listed_targets. It makes every other target skip the
  # build, which gives a package without a NIF instead of one built from source.
  defp cc_precompiler do
    [
      compilers: %{
        {:unix, :linux} => %{
          "x86_64-linux-gnu" => "x86_64-linux-gnu-",
          "aarch64-linux-gnu" => "aarch64-linux-gnu-"
        },
        {:unix, :darwin} => %{
          "aarch64-apple-darwin" => {
            "gcc",
            "g++",
            "<%= cc %> -arch arm64",
            "<%= cxx %> -arch arm64"
          }
        }
      }
    ]
  end

  defp deps do
    [
      {:nx, "~> 0.9 or ~> 1.0"},
      {:fine, "~> 0.1.6", runtime: false},
      {:elixir_make, "~> 0.10", runtime: false},
      {:cc_precompiler, "~> 0.1.6", runtime: false},
      {:ex_doc, "~> 0.37", only: :dev, runtime: false}
    ]
  end

  defp docs do
    [
      main: "readme",
      extras: ["README.md", "CHANGELOG.md"],
      source_ref: "v#{@version}"
    ]
  end

  defp package do
    [
      # MIT, inherited from onnxruntime-elixir (fishtreesugar).
      licenses: ["MIT"],
      links: %{
        "GitHub" => @source_url,
        "Upstream (onnxruntime-elixir)" => "https://github.com/fishtreesugar/onnxruntime-elixir",
        "ONNX Runtime" => "https://github.com/microsoft/onnxruntime"
      },
      files:
        ~w(.formatter.exs README.md CHANGELOG.md LICENSE Makefile mix.exs lib c_src scripts/fetch_onnxruntime.sh
           scripts/onnxruntime.sha256 checksum.exs)
    ]
  end
end
