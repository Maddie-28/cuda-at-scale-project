################################################################################
# Makefile for CUDA at Scale Batch Image Processing Pipeline
################################################################################

NVCC ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
CXX  ?= g++

CUDA_HOME ?= /usr/local/cuda
CUDA_INC  := $(if $(wildcard $(CUDA_HOME)/include),-I$(CUDA_HOME)/include,)
CUDA_LIB  := $(if $(wildcard $(CUDA_HOME)/lib64),-L$(CUDA_HOME)/lib64,)

# Portable multi-architecture PTX/CUBIN targets (Volta through Ada Lovelace)
GENCODE ?= -gencode arch=compute_70,code=sm_70 \
           -gencode arch=compute_75,code=sm_75 \
           -gencode arch=compute_80,code=sm_80 \
           -gencode arch=compute_86,code=sm_86 \
           -gencode arch=compute_89,code=sm_89 \
           -gencode arch=compute_89,code=compute_89

CXXFLAGS  := -std=c++17 -O3 -Wall -Wextra -Iinclude $(CUDA_INC)
NVCCFLAGS := -std=c++17 -O3 $(GENCODE) -Iinclude $(CUDA_INC) -Xcompiler "-Wall -Wextra"
LDFLAGS   := $(CUDA_LIB) -lcudart -lnppc -lnppif -lnppig -lnppidei -lfreeimage -ltiff

SRC_DIR   := src
OBJ_DIR   := build
BIN_DIR   := bin
TARGET    := $(BIN_DIR)/cuda_batch_processor

CPP_SRCS  := $(SRC_DIR)/main.cc $(SRC_DIR)/image_io.cc $(SRC_DIR)/cpu_reference.cc
CU_SRCS   := $(SRC_DIR)/gpu_pipeline.cu

CPP_OBJS  := $(patsubst $(SRC_DIR)/%.cc,$(OBJ_DIR)/%.o,$(CPP_SRCS))
CU_OBJS   := $(patsubst $(SRC_DIR)/%.cu,$(OBJ_DIR)/%.o,$(CU_SRCS))
OBJS      := $(CPP_OBJS) $(CU_OBJS)

.PHONY: all clean run benchmark help

all: $(TARGET)

$(TARGET): $(OBJS)
	@mkdir -p $(BIN_DIR)
	$(CXX) $(OBJS) -o $@ $(LDFLAGS)

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cc
	@mkdir -p $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cu
	@mkdir -p $(OBJ_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

run: $(TARGET)
	./run.sh

benchmark: $(TARGET)
	./$(TARGET) --input data --output results --mode full --streams 4 --benchmark --verify

clean:
	rm -rf $(OBJ_DIR) $(BIN_DIR)/cuda_batch_processor

help:
	@echo "Available make targets:"
	@echo "  make            - Build $(TARGET)"
	@echo "  make run        - Build and execute full batch run via ./run.sh"
	@echo "  make benchmark  - Build and run full batch with CPU vs GPU verification"
	@echo "  make clean      - Remove build artifacts and binary"
