NVCC     ?= nvcc
CXX      ?= g++
GPU_ARCH ?= sm_90
CXXFLAGS := -std=c++17 -O2 -I../../src
NVFLAGS  := -std=c++17 -O3 -arch=$(GPU_ARCH) -I../../src

.PHONY: all clean
all: libpbc_cuda.a

cuda_live_backend.o: cuda_live_backend.cu cuda_live_backend.h ../../src/live_backend.h
	$(NVCC) $(NVFLAGS) -c $< -o $@

libpbc_cuda.a: cuda_live_backend.o
	ar rcs $@ $<

clean:
	rm -f cuda_live_backend.o libpbc_cuda.a
