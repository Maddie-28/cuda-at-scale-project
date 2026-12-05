#ifndef CUDA_BATCH_PROCESSOR_CUDA_UTILS_H_
#define CUDA_BATCH_PROCESSOR_CUDA_UTILS_H_

#include <cuda_runtime.h>
#include <npp.h>

#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cuda_batch {

// Checks a CUDA Runtime API call and throws std::runtime_error on failure.
#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    const cudaError_t err = (call);                                          \
    if (err != cudaSuccess) {                                                \
      std::ostringstream oss;                                                \
      oss << "CUDA error at " << __FILE__ << ":" << __LINE__ << " ("         \
          << #call << "): " << cudaGetErrorString(err);                      \
      throw std::runtime_error(oss.str());                                   \
    }                                                                        \
  } while (0)

// Checks an NVIDIA Performance Primitives (NPP) status code.
#define NPP_CHECK(call)                                                      \
  do {                                                                       \
    const NppStatus status = (call);                                         \
    if (status < 0) {                                                        \
      std::ostringstream oss;                                                \
      oss << "NPP error at " << __FILE__ << ":" << __LINE__ << " ("          \
          << #call << "): status code " << static_cast<int>(status);         \
      throw std::runtime_error(oss.str());                                   \
    }                                                                        \
  } while (0)

// Prints active CUDA device and NPP library version details to stdout.
inline void PrintDeviceAndNppInfo() {
  int device_id = 0;
  CUDA_CHECK(cudaGetDevice(&device_id));
  cudaDeviceProp props{};
  CUDA_CHECK(cudaGetDeviceProperties(&props, device_id));

  int driver_ver = 0;
  int runtime_ver = 0;
  CUDA_CHECK(cudaDriverGetVersion(&driver_ver));
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));

  const NppLibraryVersion* npp_ver = nppGetLibVersion();
  std::printf("CUDA Device [%d]: %s (SM %d.%d, %d SMs, %.2f GiB VRAM)\n",
              device_id, props.name, props.major, props.minor,
              props.multiProcessorCount,
              static_cast<double>(props.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
  std::printf("CUDA Driver: %d.%d | CUDA Runtime: %d.%d | NPP: %d.%d.%d\n",
              driver_ver / 1000, (driver_ver % 100) / 10,
              runtime_ver / 1000, (runtime_ver % 100) / 10,
              npp_ver->major, npp_ver->minor, npp_ver->build);
}

// RAII wrapper for reusable device memory buffers.
template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { Release(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(other.ptr_), capacity_(other.capacity_) {
    other.ptr_ = nullptr;
    other.capacity_ = 0;
  }

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Release();
      ptr_ = other.ptr_;
      capacity_ = other.capacity_;
      other.ptr_ = nullptr;
      other.capacity_ = 0;
    }
    return *this;
  }

  // Ensures at least `count` elements are allocated on device.
  void EnsureCapacity(size_t count) {
    if (count <= capacity_) {
      return;
    }
    Release();
    CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
    capacity_ = count;
  }

  void Release() {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
      ptr_ = nullptr;
      capacity_ = 0;
    }
  }

  T* data() { return ptr_; }
  const T* data() const { return ptr_; }
  size_t capacity() const { return capacity_; }

 private:
  T* ptr_ = nullptr;
  size_t capacity_ = 0;
};

// RAII wrapper for page-locked (pinned) host memory buffers.
template <typename T>
class PinnedBuffer {
 public:
  PinnedBuffer() = default;
  ~PinnedBuffer() { Release(); }

  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;

  PinnedBuffer(PinnedBuffer&& other) noexcept
      : ptr_(other.ptr_), capacity_(other.capacity_) {
    other.ptr_ = nullptr;
    other.capacity_ = 0;
  }

  PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
    if (this != &other) {
      Release();
      ptr_ = other.ptr_;
      capacity_ = other.capacity_;
      other.ptr_ = nullptr;
      other.capacity_ = 0;
    }
    return *this;
  }

  // Ensures at least `count` elements are allocated in pinned host memory.
  void EnsureCapacity(size_t count) {
    if (count <= capacity_) {
      return;
    }
    Release();
    CUDA_CHECK(cudaMallocHost(&ptr_, count * sizeof(T)));
    capacity_ = count;
  }

  void Release() {
    if (ptr_ != nullptr) {
      cudaFreeHost(ptr_);
      ptr_ = nullptr;
      capacity_ = 0;
    }
  }

  T* data() { return ptr_; }
  const T* data() const { return ptr_; }
  size_t capacity() const { return capacity_; }

 private:
  T* ptr_ = nullptr;
  size_t capacity_ = 0;
};

}  // namespace cuda_batch

#endif  // CUDA_BATCH_PROCESSOR_CUDA_UTILS_H_
