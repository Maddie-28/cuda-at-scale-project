#include "cpu_reference.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

namespace cuda_batch {

namespace {

inline uint8_t ClampU8(int val) {
  return static_cast<uint8_t>(std::min(255, std::max(0, val)));
}

inline int ClampCoord(int c, int max_val) {
  return std::min(max_val - 1, std::max(0, c));
}

void CpuRgbToGray(const HostImage& img, std::vector<uint8_t>* out_gray) {
  const size_t num_pixels = img.num_pixels();
  out_gray->resize(num_pixels);
  if (img.channels == 1) {
    std::copy(img.data.begin(), img.data.end(), out_gray->begin());
    return;
  }
  for (size_t i = 0; i < num_pixels; ++i) {
    const float r = static_cast<float>(img.data[3 * i + 0]);
    const float g = static_cast<float>(img.data[3 * i + 1]);
    const float b = static_cast<float>(img.data[3 * i + 2]);
    (*out_gray)[i] =
        ClampU8(static_cast<int>(std::lround(0.299f * r + 0.587f * g + 0.114f * b)));
  }
}

void CpuGaussFilter(const std::vector<uint8_t>& src, int width, int height,
                    int kernel_size, std::vector<uint8_t>* dst) {
  dst->resize(src.size());
  std::vector<float> tmp(src.size(), 0.0f);

  const int radius = (kernel_size == 3) ? 1 : 2;
  // Match NVIDIA NPP's documented Gaussian sigma: 0.4 + (mask_width / 2) * 0.6.
  const float sigma = 0.4f + static_cast<float>(radius) * 0.6f;
  std::vector<float> weights(static_cast<size_t>(2 * radius + 1), 0.0f);
  float weight_sum = 0.0f;
  for (int k = -radius; k <= radius; ++k) {
    const float w =
        std::exp(-static_cast<float>(k * k) / (2.0f * sigma * sigma));
    weights[static_cast<size_t>(k + radius)] = w;
    weight_sum += w;
  }
  for (float& w : weights) {
    w /= weight_sum;
  }

  // Horizontal pass.
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      float acc = 0.0f;
      for (int k = -radius; k <= radius; ++k) {
        const int sx = ClampCoord(x + k, width);
        acc += weights[k + radius] * static_cast<float>(src[y * width + sx]);
      }
      tmp[y * width + x] = acc;
    }
  }

  // Vertical pass.
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      float acc = 0.0f;
      for (int k = -radius; k <= radius; ++k) {
        const int sy = ClampCoord(y + k, height);
        acc += weights[k + radius] * tmp[sy * width + x];
      }
      (*dst)[y * width + x] = ClampU8(static_cast<int>(std::lround(acc)));
    }
  }
}

void CpuSobelMagnitude(const std::vector<uint8_t>& src, int width, int height,
                       std::vector<uint8_t>* edges) {
  edges->resize(src.size());
  for (int y = 0; y < height; ++y) {
    const int ym1 = ClampCoord(y - 1, height);
    const int yp1 = ClampCoord(y + 1, height);
    for (int x = 0; x < width; ++x) {
      const int xm1 = ClampCoord(x - 1, width);
      const int xp1 = ClampCoord(x + 1, width);

      const int tl = src[ym1 * width + xm1];
      const int tc = src[ym1 * width + x];
      const int tr = src[ym1 * width + xp1];
      const int ml = src[y * width + xm1];
      const int mr = src[y * width + xp1];
      const int bl = src[yp1 * width + xm1];
      const int bc = src[yp1 * width + x];
      const int br = src[yp1 * width + xp1];

      const int gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const int gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      const int mag = static_cast<int>(
          std::lround(std::hypot(static_cast<float>(gx), static_cast<float>(gy))));
      (*edges)[y * width + x] = ClampU8(mag);
    }
  }
}

void CpuHistogramEqualizeAndBlend(const std::vector<uint8_t>& src,
                                  const std::vector<uint8_t>& edges,
                                  bool blend_edges, float alpha,
                                  std::vector<uint8_t>* dst) {
  const size_t num_pixels = src.size();
  dst->resize(num_pixels);

  unsigned int hist[256] = {};
  for (size_t i = 0; i < num_pixels; ++i) {
    ++hist[src[i]];
  }

  unsigned int cdf[256] = {};
  unsigned int running = 0;
  unsigned int cdf_min = 0;
  for (int i = 0; i < 256; ++i) {
    running += hist[i];
    cdf[i] = running;
    if (cdf_min == 0 && running > 0) {
      cdf_min = running;
    }
  }

  uint8_t lut[256] = {};
  const unsigned int denom =
      (num_pixels > cdf_min) ? (static_cast<unsigned int>(num_pixels) - cdf_min)
                             : 1U;
  for (int i = 0; i < 256; ++i) {
    const unsigned int num = (cdf[i] > cdf_min) ? (cdf[i] - cdf_min) : 0U;
    const float norm =
        (static_cast<float>(num) / static_cast<float>(denom)) * 255.0f;
    lut[i] = ClampU8(static_cast<int>(std::lround(norm)));
  }

  for (size_t i = 0; i < num_pixels; ++i) {
    const float eq_val = static_cast<float>(lut[src[i]]);
    if (!blend_edges) {
      (*dst)[i] = static_cast<uint8_t>(eq_val);
    } else {
      const float edge_val = static_cast<float>(edges[i]);
      (*dst)[i] = ClampU8(
          static_cast<int>(std::lround((1.0f - alpha) * eq_val + alpha * edge_val)));
    }
  }
}

}  // namespace

CpuBenchmarkSummary RunCpuReferenceBenchmark(
    const std::vector<HostImage>& images, const PipelineConfig& config,
    const std::vector<ProcessedImageResult>* gpu_results, int max_images) {
  CpuBenchmarkSummary summary;
  if (images.empty()) {
    return summary;
  }

  const size_t limit = (max_images > 0)
                           ? std::min(images.size(), static_cast<size_t>(max_images))
                           : images.size();

  std::vector<uint8_t> gray;
  std::vector<uint8_t> blurred;
  std::vector<uint8_t> edges;
  std::vector<uint8_t> output;

  double total_abs_err = 0.0;
  size_t total_compared_pixels = 0;
  double min_psnr = std::numeric_limits<double>::infinity();

  const auto start = std::chrono::steady_clock::now();

  for (size_t i = 0; i < limit; ++i) {
    const HostImage& img = images[i];
    CpuRgbToGray(img, &gray);
    CpuGaussFilter(gray, img.width, img.height, config.gauss_kernel_size,
                   &blurred);
    if (config.mode != PipelineMode::kDenoiseEqualize) {
      CpuSobelMagnitude(blurred, img.width, img.height, &edges);
    }
    if (config.mode == PipelineMode::kEdges) {
      output = edges;
    } else {
      CpuHistogramEqualizeAndBlend(blurred, edges,
                                   config.mode == PipelineMode::kFull,
                                   config.edge_blend_alpha, &output);
    }

    summary.total_megapixels +=
        static_cast<double>(img.num_pixels()) / 1000000.0;

    if (gpu_results != nullptr && i < gpu_results->size()) {
      const ProcessedImageResult& gpu = (*gpu_results)[i];
      if (gpu.output.size() == output.size()) {
        double sq_err = 0.0;
        for (size_t p = 0; p < output.size(); ++p) {
          const double diff =
              static_cast<double>(output[p]) - static_cast<double>(gpu.output[p]);
          total_abs_err += std::abs(diff);
          sq_err += diff * diff;
        }
        total_compared_pixels += output.size();
        const double mse = sq_err / static_cast<double>(output.size());
        const double psnr =
            (mse > 1e-12) ? (10.0 * std::log10((255.0 * 255.0) / mse)) : 99.99;
        min_psnr = std::min(min_psnr, psnr);
      }
    }
  }

  const auto end = std::chrono::steady_clock::now();
  summary.images_benchmarked = static_cast<int>(limit);
  summary.wall_cpu_ms =
      std::chrono::duration<double, std::milli>(end - start).count();
  summary.throughput_mpix_per_sec =
      (summary.wall_cpu_ms > 0.0)
          ? (summary.total_megapixels / (summary.wall_cpu_ms / 1000.0))
          : 0.0;

  if (total_compared_pixels > 0) {
    summary.mean_abs_error =
        total_abs_err / static_cast<double>(total_compared_pixels);
    summary.min_psnr_db = std::isinf(min_psnr) ? 99.99 : min_psnr;
  }
  return summary;
}

}  // namespace cuda_batch
