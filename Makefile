# Builds the NIF and puts the ONNX Runtime library it loads next to it.
#
# The NIF needs only the ONNX Runtime headers, which are in c_src/onnxruntime.
# It opens the library at run time, so the two are independent. mix.exs picks
# the library from `config :bodge_onnx, :onnxruntime` and passes it on as
# ORT_VARIANT, ORT_URL, ORT_SHA256 and ORT_LIB_DIR: see
# scripts/fetch_onnxruntime.sh.
#
#   ORT_INCLUDE_DIR   headers to build against instead of the bundled ones

PRIV_DIR := $(MIX_APP_PATH)/priv
NIF_PATH := $(PRIV_DIR)/bodge_onnx.so
C_SRC := $(shell pwd)/c_src
ONNXRUNTIME_VERSION ?= 1.32.0
ORT_INCLUDE_DIR ?= $(C_SRC)/onnxruntime
ORT_MACHINE := $(shell $(CXX) -dumpmachine)

CXXFLAGS ?= -O2
CXXFLAGS += -std=c++17 -fPIC -fvisibility=hidden -Wall -Wextra -Wno-unused-parameter
CPPFLAGS += -I$(ERTS_INCLUDE_DIR) -I$(FINE_INCLUDE_DIR) -I$(ORT_INCLUDE_DIR)

ifneq (,$(findstring darwin,$(ORT_MACHINE)))
  LDFLAGS += -shared -undefined dynamic_lookup -flat_namespace
  ORT_LIB_NAME := libonnxruntime.dylib
else
  # libstdc++ goes into the NIF, so it loads on targets that have none.
  LDFLAGS += -shared -static-libstdc++ -static-libgcc -ldl
  ORT_LIB_NAME := libonnxruntime.so
endif

SOURCES := $(wildcard $(C_SRC)/*.cpp)

ifneq ($(strip $(ORT_LIB_DIR)),)
  ORT_VARIANT ?= path
endif

export ORT_VARIANT ORT_URL ORT_SHA256 ORT_LIB_DIR

.PHONY: all clean onnxruntime

all: $(NIF_PATH) onnxruntime
	@ echo > /dev/null

$(NIF_PATH): $(SOURCES) Makefile
	@ mkdir -p $(PRIV_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(SOURCES) $(LDFLAGS) -o $(NIF_PATH)

# The script does nothing when the library in priv is the one asked for.
onnxruntime:
	@ scripts/fetch_onnxruntime.sh "$(ONNXRUNTIME_VERSION)" "$(ORT_MACHINE)" "$(PRIV_DIR)"

clean:
	$(RM) $(NIF_PATH) $(PRIV_DIR)/libonnxruntime* $(PRIV_DIR)/.onnxruntime
