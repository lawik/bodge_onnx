// The NIF does not link against ONNX Runtime. It opens the library at run time
// (see load_library), so one build of the NIF works with any ONNX Runtime
// build that is at least as new as the headers in c_src/onnxruntime.
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#undef ORT_API_MANUAL_INIT

#include <fine.hpp>

#include <dlfcn.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace atoms {
auto f = fine::Atom("f");
auto bf = fine::Atom("bf");
auto s = fine::Atom("s");
auto u = fine::Atom("u");
auto path = fine::Atom("path");
auto binary = fine::Atom("binary");
} // namespace atoms

using DTypeTerm = std::tuple<fine::Atom, uint64_t>;
using ShapeTerm = std::vector<std::optional<int64_t>>;
// {name, type, shape}; the type is absent for a value that is not a tensor of
// numbers.
using IOTerm = std::tuple<std::string, std::optional<DTypeTerm>, ShapeTerm>;
using OptionsTerm = std::vector<std::tuple<std::string, std::string>>;
using ProviderTerm = std::tuple<std::string, OptionsTerm>;
// {name, data, shape, type}
using InputTerm =
    std::tuple<std::string, ErlNifBinary, std::vector<int64_t>, DTypeTerm>;
// {data, shape, type}
using OutputTerm = std::tuple<fine::Term, std::vector<int64_t>, DTypeTerm>;

// Fine only keeps the message of a std::runtime_error, and Ort::Exception is
// not one. Every NIF that calls ONNX Runtime does so through this.
template <typename F> static auto with_ort_errors(F &&body) {
  try {
    return body();
  } catch (const Ort::Exception &error) {
    throw std::runtime_error(error.what());
  }
}

// ---------------------------------------------------------------------------
// The ONNX Runtime library
// ---------------------------------------------------------------------------

struct Runtime {
  std::string path;
  std::string version;
  // Never destroyed: ONNX Runtime does not survive the teardown of its
  // environment from a static destructor while the VM exits.
  Ort::Env *env = nullptr;
};

static std::mutex runtime_mutex;
static Runtime *runtime = nullptr;

static Runtime &loaded_runtime() {
  std::lock_guard<std::mutex> lock(runtime_mutex);

  if (runtime == nullptr) {
    throw std::runtime_error("the ONNX Runtime library is not loaded");
  }

  return *runtime;
}

// Opens the ONNX Runtime library at `path` and returns its version. Calling
// it again with the same path is a no-op; a second library cannot be loaded.
std::string load_library(ErlNifEnv *, std::string path, bool telemetry) {
  return with_ort_errors([&] {
  std::lock_guard<std::mutex> lock(runtime_mutex);

  if (runtime != nullptr) {
    if (runtime->path == path) {
      return runtime->version;
    }

    throw std::runtime_error("ONNX Runtime is already loaded from " +
                             runtime->path);
  }

  // Microsoft's builds upload usage events and create a persistent device
  // identifier unless this is set before the library initializes. os:putenv
  // does not reach the C environment, so it has to happen here.
  if (!telemetry) {
    setenv("ORT_DISABLE_TELEMETRY", "1", 1);
  }

  void *handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);

  if (handle == nullptr) {
    const char *reason = dlerror();
    throw std::runtime_error("cannot open the ONNX Runtime library: " +
                             std::string(reason ? reason : path.c_str()));
  }

  using GetApiBase = const OrtApiBase *(ORT_API_CALL *)(void);
  auto get_api_base =
      reinterpret_cast<GetApiBase>(dlsym(handle, "OrtGetApiBase"));

  if (get_api_base == nullptr) {
    dlclose(handle);
    throw std::runtime_error(path + " is not an ONNX Runtime library");
  }

  const OrtApiBase *base = get_api_base();
  std::string version = base->GetVersionString();
  const OrtApi *api = base->GetApi(ORT_API_VERSION);

  if (api == nullptr) {
    dlclose(handle);
    std::ostringstream message;
    message << "ONNX Runtime " << version << " at " << path
            << " is older than the API version " << ORT_API_VERSION
            << " this NIF was built for";
    throw std::runtime_error(message.str());
  }

  Ort::InitApi(api);

  auto loaded = new Runtime();
  loaded->path = path;
  loaded->version = version;
  loaded->env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "bodge_onnx");
  runtime = loaded;

  return version;
  });
}

// Registers a plugin execution provider library under `name`. Its devices
// can then be named in the providers of a session.
fine::Ok<> register_provider_library(ErlNifEnv *, std::string name,
                                     std::string path) {
  return with_ort_errors([&] {
  loaded_runtime().env->RegisterExecutionProviderLibrary(name.c_str(), path);
  return fine::Ok<>();
  });
}

// The devices of the registered execution providers:
// {provider name, vendor, device type}.
std::vector<std::tuple<std::string, std::string, std::string>>
provider_devices(ErlNifEnv *) {
  return with_ort_errors([&] {
  std::vector<std::tuple<std::string, std::string, std::string>> result;

  for (auto &device : loaded_runtime().env->GetEpDevices()) {
    std::string type;

    switch (device.Device().Type()) {
    case OrtHardwareDeviceType_CPU:
      type = "cpu";
      break;
    case OrtHardwareDeviceType_GPU:
      type = "gpu";
      break;
    case OrtHardwareDeviceType_NPU:
      type = "npu";
      break;
    default:
      type = "unknown";
    }

    result.emplace_back(device.EpName(), device.EpVendor(), type);
  }

  return result;
  });
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

static size_t element_size(ONNXTensorElementDataType type) {
  switch (type) {
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    return 1;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    return 2;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    return 4;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    return 8;
  default:
    return 0;
  }
}

static ONNXTensorElementDataType decode_dtype(const DTypeTerm &term) {
  auto [kind, bits] = term;

  if (kind == atoms::f && bits == 16)
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
  if (kind == atoms::f && bits == 32)
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  if (kind == atoms::f && bits == 64)
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
  if (kind == atoms::bf && bits == 16)
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
  if (kind == atoms::s && bits == 8)
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
  if (kind == atoms::s && bits == 16)
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16;
  if (kind == atoms::s && bits == 32)
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
  if (kind == atoms::s && bits == 64)
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  if (kind == atoms::u && bits == 8)
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  if (kind == atoms::u && bits == 16)
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16;
  if (kind == atoms::u && bits == 32)
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32;
  if (kind == atoms::u && bits == 64)
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64;

  throw std::invalid_argument("ONNX Runtime has no tensor type for " +
                              kind.to_string() + std::to_string(bits));
}

// ONNX booleans are one byte each, so they map to u8.
static std::optional<DTypeTerm> encode_dtype(ONNXTensorElementDataType type) {
  switch (type) {
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
    return DTypeTerm{atoms::f, 16};
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    return DTypeTerm{atoms::f, 32};
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
    return DTypeTerm{atoms::f, 64};
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
    return DTypeTerm{atoms::bf, 16};
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    return DTypeTerm{atoms::s, 8};
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    return DTypeTerm{atoms::s, 16};
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    return DTypeTerm{atoms::s, 32};
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    return DTypeTerm{atoms::s, 64};
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
    return DTypeTerm{atoms::u, 8};
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
    return DTypeTerm{atoms::u, 16};
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
    return DTypeTerm{atoms::u, 32};
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
    return DTypeTerm{atoms::u, 64};
  default:
    return std::nullopt;
  }
}

// ---------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------

struct IOInfo {
  std::string name;
  // Unset for a value that is not a tensor.
  std::optional<ONNXTensorElementDataType> type;
  std::vector<int64_t> shape;
};

static GraphOptimizationLevel graph_optimization_level(int64_t level) {
  switch (level) {
  case 0:
    return ORT_DISABLE_ALL;
  case 1:
    return ORT_ENABLE_BASIC;
  case 2:
    return ORT_ENABLE_EXTENDED;
  case 3:
    return ORT_ENABLE_ALL;
  default:
    throw std::invalid_argument("the optimization level must be 0, 1, 2 or 3");
  }
}

static bool is_cpu_provider(const std::string &name) {
  return name == "cpu" || name == "CPU" || name == "CPUExecutionProvider";
}

static void append_provider(Runtime &rt, Ort::SessionOptions &options,
                            const ProviderTerm &provider) {
  auto &[name, entries] = provider;

  if (is_cpu_provider(name)) {
    return;
  }

  std::unordered_map<std::string, std::string> provider_options;

  for (auto &[key, value] : entries) {
    provider_options[key] = value;
  }

  // ONNX Runtime does not take these two by name.
  if (name == "CUDA" || name == "cuda" || name == "CUDAExecutionProvider") {
    Ort::CUDAProviderOptions cuda;
    cuda.Update(provider_options);
    options.AppendExecutionProvider_CUDA_V2(*cuda);
    return;
  }

  if (name == "TensorRT" || name == "tensorrt" ||
      name == "TensorrtExecutionProvider") {
    Ort::TensorRTProviderOptions tensorrt;
    tensorrt.Update(provider_options);
    options.AppendExecutionProvider_TensorRT_V2(*tensorrt);
    return;
  }

  // A provider from a registered plugin library is selected by its devices.
  std::vector<Ort::ConstEpDevice> devices;

  for (auto &device : rt.env->GetEpDevices()) {
    if (name == device.EpName()) {
      devices.push_back(device);
    }
  }

  if (!devices.empty()) {
    options.AppendExecutionProvider_V2(*rt.env, devices, provider_options);
  } else {
    options.AppendExecutionProvider(name, provider_options);
  }
}

class Session {
public:
  Session(Runtime &rt, const void *model, size_t model_size, bool is_path,
          const Ort::SessionOptions &options)
      : session(nullptr) {
    if (is_path) {
      std::string path(static_cast<const char *>(model), model_size);
      session = Ort::Session(*rt.env, path.c_str(), options);
    } else {
      session = Ort::Session(*rt.env, model, model_size, options);
    }

    Ort::AllocatorWithDefaultOptions allocator;

    for (size_t i = 0; i < session.GetInputCount(); ++i) {
      auto name = session.GetInputNameAllocated(i, allocator);
      inputs.push_back(io_info(name.get(), session.GetInputTypeInfo(i)));
    }

    for (size_t i = 0; i < session.GetOutputCount(); ++i) {
      auto name = session.GetOutputNameAllocated(i, allocator);
      outputs.push_back(io_info(name.get(), session.GetOutputTypeInfo(i)));
    }
  }

  const IOInfo *find_input(const std::string &name) const {
    for (auto &input : inputs) {
      if (input.name == name)
        return &input;
    }

    return nullptr;
  }

  Ort::Session session;
  std::vector<IOInfo> inputs;
  std::vector<IOInfo> outputs;

private:
  static IOInfo io_info(const char *name, const Ort::TypeInfo &type_info) {
    IOInfo info;
    info.name = name;

    if (type_info.GetONNXType() == ONNX_TYPE_TENSOR) {
      auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
      info.type = tensor_info.GetElementType();
      info.shape = tensor_info.GetShape();
    }

    return info;
  }
};

FINE_RESOURCE(Session);

// Keeps the value of an output alive for the binary that points into it.
class OutputValue {
public:
  OutputValue(Ort::Value &&value, fine::ResourcePtr<Session> session)
      : value(std::move(value)), session(std::move(session)) {}

  Ort::Value value;

private:
  // The allocator of the value belongs to the session.
  fine::ResourcePtr<Session> session;
};

FINE_RESOURCE(OutputValue);

fine::ResourcePtr<Session>
create_session(ErlNifEnv *, fine::Atom source_kind, ErlNifBinary source,
               std::vector<ProviderTerm> providers, int64_t optimization_level,
               int64_t intra_op_threads, int64_t inter_op_threads,
               bool parallel, int64_t log_level, OptionsTerm config_entries,
               std::vector<std::tuple<std::string, int64_t>> dimensions,
               std::optional<std::string> optimized_model_path) {
  return with_ort_errors([&] {
  auto &rt = loaded_runtime();

  Ort::SessionOptions options;
  options.SetGraphOptimizationLevel(
      graph_optimization_level(optimization_level));
  options.SetExecutionMode(parallel ? ORT_PARALLEL : ORT_SEQUENTIAL);
  options.SetLogSeverityLevel(static_cast<int>(log_level));

  if (intra_op_threads > 0) {
    options.SetIntraOpNumThreads(static_cast<int>(intra_op_threads));
  }

  if (inter_op_threads > 0) {
    options.SetInterOpNumThreads(static_cast<int>(inter_op_threads));
  }

  for (auto &[key, value] : config_entries) {
    options.AddConfigEntry(key.c_str(), value.c_str());
  }

  for (auto &[name, size] : dimensions) {
    options.AddFreeDimensionOverrideByName(name.c_str(), size);
  }

  if (optimized_model_path) {
    options.SetOptimizedModelFilePath(optimized_model_path->c_str());
  }

  for (auto &provider : providers) {
    append_provider(rt, options, provider);
  }

  return fine::make_resource<Session>(rt, source.data, source.size,
                                      source_kind == atoms::path, options);
  });
}

static ShapeTerm shape_term(const std::vector<int64_t> &shape) {
  ShapeTerm result;
  result.reserve(shape.size());

  for (auto dim : shape) {
    if (dim < 0) {
      result.push_back(std::nullopt);
    } else {
      result.push_back(dim);
    }
  }

  return result;
}

static std::vector<IOTerm> io_terms(const std::vector<IOInfo> &infos) {
  std::vector<IOTerm> result;
  result.reserve(infos.size());

  for (auto &info : infos) {
    std::optional<DTypeTerm> type;

    if (info.type) {
      type = encode_dtype(*info.type);
    }

    result.emplace_back(info.name, type, shape_term(info.shape));
  }

  return result;
}

std::tuple<std::vector<IOTerm>, std::vector<IOTerm>>
session_info(ErlNifEnv *, fine::ResourcePtr<Session> session) {
  return {io_terms(session->inputs), io_terms(session->outputs)};
}

// The data of an input: the bytes of the Erlang binary, or an aligned copy.
struct InputBuffer {
  const uint8_t *data;
  size_t size;
  std::vector<uint64_t> aligned;
};

static bool overlaps(const std::vector<InputBuffer> &buffers,
                     const uint8_t *data) {
  for (auto &buffer : buffers) {
    if (data >= buffer.data && data < buffer.data + buffer.size) {
      return true;
    }
  }

  return false;
}

// Runs the session. Inputs are read in place from the given binaries, and each
// output is a binary that points into the memory ONNX Runtime wrote it to.
std::vector<OutputTerm> run(ErlNifEnv *env, fine::ResourcePtr<Session> session,
                            std::vector<InputTerm> inputs,
                            std::vector<std::string> output_names) {
  return with_ort_errors([&] {
  static const uint8_t no_data = 0;
  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  std::vector<const char *> input_name_ptrs;
  std::vector<Ort::Value> input_values;
  std::vector<InputBuffer> buffers;
  input_name_ptrs.reserve(inputs.size());
  input_values.reserve(inputs.size());
  buffers.reserve(inputs.size());

  for (auto &[name, binary, shape, dtype_term] : inputs) {
    auto dtype = decode_dtype(dtype_term);
    auto declared = session->find_input(name);

    if (declared == nullptr) {
      throw std::invalid_argument("the model has no input named " + name);
    }

    // Nx has no boolean type: u8 stands in for it.
    if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 && declared->type &&
        *declared->type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL) {
      dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
    }

    size_t width = element_size(dtype);
    size_t count = 1;

    for (auto dim : shape) {
      if (dim < 0) {
        throw std::invalid_argument("input " + name +
                                    " has a negative dimension");
      }

      count *= static_cast<size_t>(dim);
    }

    if (count * width != binary.size) {
      std::ostringstream message;
      message << "input " << name << " has " << binary.size
              << " bytes of data, but its shape and type need "
              << count * width;
      throw std::invalid_argument(message.str());
    }

    InputBuffer buffer;
    buffer.data = binary.size == 0 ? &no_data : binary.data;
    buffer.size = binary.size;

    // A sub-binary can start at any byte. ONNX Runtime reads whole elements.
    if (reinterpret_cast<uintptr_t>(buffer.data) % width != 0) {
      buffer.aligned.resize((binary.size + 7) / 8);
      std::memcpy(buffer.aligned.data(), binary.data, binary.size);
      buffer.data = reinterpret_cast<const uint8_t *>(buffer.aligned.data());
    }

    buffers.push_back(std::move(buffer));
    auto &stored = buffers.back();

    input_name_ptrs.push_back(name.c_str());
    input_values.emplace_back(Ort::Value::CreateTensor(
        memory, const_cast<uint8_t *>(stored.data), stored.size, shape.data(),
        shape.size(), dtype));
  }

  std::vector<const char *> output_name_ptrs;
  output_name_ptrs.reserve(output_names.size());

  for (auto &name : output_names) {
    output_name_ptrs.push_back(name.c_str());
  }

  auto outputs = session->session.Run(
      Ort::RunOptions{nullptr}, input_name_ptrs.data(), input_values.data(),
      input_values.size(), output_name_ptrs.data(), output_name_ptrs.size());

  std::vector<OutputTerm> result;
  result.reserve(outputs.size());

  for (size_t i = 0; i < outputs.size(); ++i) {
    auto &output = outputs[i];

    if (!output.IsTensor()) {
      throw std::runtime_error("output " + output_names[i] +
                               " is not a tensor");
    }

    auto info = output.GetTensorTypeAndShapeInfo();
    auto dtype = encode_dtype(info.GetElementType());

    if (!dtype) {
      throw std::runtime_error("output " + output_names[i] +
                               " has an element type that Nx cannot hold");
    }

    auto shape = info.GetShape();
    size_t bytes =
        info.GetElementCount() * element_size(info.GetElementType());
    auto data = static_cast<const uint8_t *>(output.GetTensorRawData());

    // An output that the graph passes through from an input still points at
    // the binary of that input, which this call does not own.
    if (bytes == 0 || overlaps(buffers, data)) {
      result.emplace_back(
          fine::make_new_binary(env, reinterpret_cast<const char *>(data),
                                bytes),
          shape, *dtype);
    } else {
      auto value =
          fine::make_resource<OutputValue>(std::move(output), session);
      result.emplace_back(
          fine::make_resource_binary(
              env, value, reinterpret_cast<const char *>(data), bytes),
          shape, *dtype);
    }
  }

  return result;
  });
}

FINE_NIF(load_library, ERL_NIF_DIRTY_JOB_IO_BOUND);
FINE_NIF(register_provider_library, ERL_NIF_DIRTY_JOB_IO_BOUND);
FINE_NIF(provider_devices, 0);
FINE_NIF(create_session, ERL_NIF_DIRTY_JOB_CPU_BOUND);
FINE_NIF(session_info, 0);
FINE_NIF(run, ERL_NIF_DIRTY_JOB_CPU_BOUND);

FINE_INIT("Elixir.BodgeOnnx.Native");
