NVCC ?= nvcc
BUILD_DIR ?= build
TARGET ?= gemm
SRC := src/main.cu
HEADERS := src/gemm_kernels.cuh src/utils.hh

CUDA_ARCH ?= sm_80
NVCCFLAGS := -O3 -std=c++17 -lineinfo -Xcompiler -Wall
# NVCCFLAGS := -O0 -G -std=c++17 -Xcompiler -Wall
LDLIBS := -lcublas

.PHONY: all run clean

all: $(BUILD_DIR)/$(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/$(TARGET): $(SRC) $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) $< -o $@ $(LDLIBS)

run: $(BUILD_DIR)/$(TARGET)
	./$(BUILD_DIR)/$(TARGET)

clean:
	rm -f $(BUILD_DIR)/$(TARGET)
