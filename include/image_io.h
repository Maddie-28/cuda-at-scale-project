#ifndef CUDA_BATCH_PROCESSOR_IMAGE_IO_H_
#define CUDA_BATCH_PROCESSOR_IMAGE_IO_H_

#include <cstdint>
#include <string>
#include <vector>

namespace cuda_batch {

// Top-down tightly packed 8-bit host image (1-channel gray or 3-channel RGB).
struct HostImage {
  std::string path;
  std::string name;
  int width = 0;
  int height = 0;
  int channels = 0;  // 1 (Gray) or 3 (RGB)
  std::vector<uint8_t> data;

  size_t num_pixels() const {
    return static_cast<size_t>(width) * static_cast<size_t>(height);
  }
};

// RAII initializer for FreeImage library.
class FreeImageGuard {
 public:
  FreeImageGuard();
  ~FreeImageGuard();
  FreeImageGuard(const FreeImageGuard&) = delete;
  FreeImageGuard& operator=(const FreeImageGuard&) = delete;
};

// Discovers all supported image files recursively under `input_path`.
std::vector<std::string> DiscoverImages(const std::string& input_path);

// Loads an image file (TIFF, PNG, JPEG, PGM, BMP) into top-down HostImage.
bool LoadImage(const std::string& file_path, HostImage* out_image);

// Saves a 1-channel or 3-channel top-down buffer as a PNG image.
bool SavePng(const std::string& file_path, const uint8_t* data, int width,
             int height, int channels);

// Saves a 3-panel horizontal comparison PNG (input | edges | enhanced).
bool SaveComparisonPng(const std::string& file_path,
                       const uint8_t* left_gray,
                       const uint8_t* mid_gray,
                       const uint8_t* right_gray,
                       int width, int height);

}  // namespace cuda_batch

#endif  // CUDA_BATCH_PROCESSOR_IMAGE_IO_H_
