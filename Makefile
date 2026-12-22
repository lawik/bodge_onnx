# Builds the NIF and puts the ONNX Runtime library it loads next to it.
#
# The NIF needs only the ONNX Runtime headers, which are in c_src/onnxruntime.
# It opens the library at run time, so the two are independent:
#
#   ORT_INCLUDE_DIR      headers to build against instead of the bundled ones
#   ORT_LIB_DIR          directory to copy libonnxruntime from instead of
#                        downloading it
#   BODGE_ONNX_NO_LIBRARY=1   put no library in priv (set :library at run time)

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

ORT_LIB_PATH := $(PRIV_DIR)/$(ORT_LIB_NAME)
SOURCES := $(wildcard $(C_SRC)/*.cpp)

ifeq ($(BODGE_ONNX_NO_LIBRARY),1)
  ORT_LIB_PATH :=
endif

.PHONY: all clean

all: $(NIF_PATH) $(ORT_LIB_PATH)
	@ echo > /dev/null

$(NIF_PATH): $(SOURCES) Makefile
	@ mkdir -p $(PRIV_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(SOURCES) $(LDFLAGS) -o $(NIF_PATH)

ifneq ($(strip $(ORT_LIB_DIR)),)
$(ORT_LIB_PATH):
	@ mkdir -p $(PRIV_DIR)
	cp -L $(ORT_LIB_DIR)/$(ORT_LIB_NAME) $(ORT_LIB_PATH)
	@ if [ -f $(ORT_LIB_DIR)/libonnxruntime_providers_shared.so ]; then \
		cp -L $(ORT_LIB_DIR)/libonnxruntime_providers_shared.so $(PRIV_DIR)/; \
	fi
else
$(ORT_LIB_PATH):
	@ mkdir -p $(PRIV_DIR)
	@ scripts/fetch_onnxruntime.sh "$(ONNXRUNTIME_VERSION)" "$(ORT_MACHINE)" "$(PRIV_DIR)"
endif

clean:
	$(RM) $(NIF_PATH) $(PRIV_DIR)/libonnxruntime*
