#include "gpu_pipeline.cuh"

#include <cuda_runtime.h>
#include <npp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <vector>

#include "cuda_utils.h"

namespace fs = std::filesystem;

namespace cuda_batch {

namespace {

constexpr int kHistBins = 256;
constexpr int kBlockSize1D = 256;

// Converts interleaved 3-channel RGB image to 8-bit grayscale luminance.
__global__ void RgbToGrayKernel(const uint8_t* __restrict__ rgb,
                                uint8_t* __restrict__ gray, int num_pixels) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_pixels) {
    return;
  }
  const int base = idx * 3;
  const float r = static_cast<float>(rgb[base + 0]);
  const float g = static_cast<float>(rgb[base + 1]);
  const float b = static_cast<float>(rgb[base + 2]);
  const int lum = __float2int_rn(0.299f * r + 0.587f * g + 0.114f * b);
  gray[idx] = static_cast<uint8_t>(min(255, max(0, lum)));
}

// Computes clamped 8-bit gradient magnitude sqrt(gx^2 + gy^2) from 16-bit
// horizontal and vertical Sobel responses.
__global__ void SobelMagnitudeKernel(const int16_t* __restrict__ sobel_x,
                                     const int16_t* __restrict__ sobel_y,
                                     uint8_t* __restrict__ edges,
                                     int num_pixels) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_pixels) {
    return;
  }
  const float gx = static_cast<float>(sobel_x[idx]);
  const float gy = static_cast<float>(sobel_y[idx]);
  const int mag = __float2int_rn(hypotf(gx, gy));
  edges[idx] = static_cast<uint8_t>(min(255, max(0, mag)));
}

// Accumulates a 256-bin intensity histogram using shared-memory privatization
// to minimize global atomic contention.
__global__ void ComputeHistogramKernel(const uint8_t* __restrict__ img,
                                       unsigned int* __restrict__ global_hist,
                                       int num_pixels) {
  __shared__ unsigned int local_hist[kHistBins];
  if (threadIdx.x < kHistBins) {
    local_hist[threadIdx.x] = 0U;
  }
  __syncthreads();

  const int stride = blockDim.x * gridDim.x;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < num_pixels;
       idx += stride) {
    atomicAdd(&local_hist[img[idx]], 1U);
  }
  __syncthreads();

  if (threadIdx.x < kHistBins && local_hist[threadIdx.x] > 0U) {
    atomicAdd(&global_hist[threadIdx.x], local_hist[threadIdx.x]);
  }
}

// Single-block kernel (256 threads) computing the normalized CDF lookup table
// from the 256-bin histogram completely on the GPU.
__global__ void ComputeCdfLutKernel(const unsigned int* __restrict__ hist,
                                    uint8_t* __restrict__ lut, int num_pixels) {
  __shared__ unsigned int cdf[kHistBins];
  const int tid = threadIdx.x;
  cdf[tid] = hist[tid];
  __syncthreads();

  // Blelloch / Hillis-Steele inclusive scan across 256 bins.
  for (int offset = 1; offset < kHistBins; offset <<= 1) {
    unsigned int val = 0U;
    if (tid >= offset) {
      val = cdf[tid - offset];
    }
    __syncthreads();
    if (tid >= offset) {
      cdf[tid] += val;
    }
    __syncthreads();
  }

  // Locate first non-zero CDF bin for standard histogram equalization scaling.
  __shared__ unsigned int cdf_min;
  if (tid == 0) {
    unsigned int min_val = 0U;
    for (int i = 0; i < kHistBins; ++i) {
      if (cdf[i] > 0U) {
        min_val = cdf[i];
        break;
      }
    }
    cdf_min = min_val;
  }
  __syncthreads();

  const unsigned int denom =
      (num_pixels > static_cast<int>(cdf_min))
          ? static_cast<unsigned int>(num_pixels) - cdf_min
          : 1U;
  const float norm =
      (static_cast<float>(cdf[tid] > cdf_min ? (cdf[tid] - cdf_min) : 0U) /
       static_cast<float>(denom)) *
      255.0f;
  lut[tid] = static_cast<uint8_t>(min(255, max(0, __float2int_rn(norm))));
}

// Applies the 256-entry CDF LUT via shared memory and optionally blends the
// Sobel edge magnitude overlay for structural enhancement.
__global__ void ApplyLutAndBlendKernel(const uint8_t* __restrict__ src,
                                       const uint8_t* __restrict__ edges,
                                       const uint8_t* __restrict__ lut,
                                       uint8_t* __restrict__ dst,
                                       int num_pixels, bool blend_edges,
                                       float alpha) {
  __shared__ uint8_t shared_lut[kHistBins];
  if (threadIdx.x < kHistBins) {
    shared_lut[threadIdx.x] = lut[threadIdx.x];
  }
  __syncthreads();

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_pixels) {
    return;
  }

  const float eq_val = static_cast<float>(shared_lut[src[idx]]);
  if (!blend_edges) {
    dst[idx] = static_cast<uint8_t>(eq_val);
    return;
  }

  const float edge_val = static_cast<float>(edges[idx]);
  const int blended =
      __float2int_rn((1.0f - alpha) * eq_val + alpha * edge_val);
  dst[idx] = static_cast<uint8_t>(min(255, max(0, blended)));
}

// Holds pre-allocated stream-local resources to avoid per-image cudaMalloc.
struct StreamSlot {
  cudaStream_t stream = nullptr;
  NppStreamContext npp_ctx{};

  PinnedBuffer<uint8_t> h_src;
  PinnedBuffer<uint8_t> h_gray_in;
  PinnedBuffer<uint8_t> h_edges;
  PinnedBuffer<uint8_t> h_dst;

  DeviceBuffer<uint8_t> d_rgb;
  DeviceBuffer<uint8_t> d_gray;
  DeviceBuffer<uint8_t> d_blurred;
  DeviceBuffer<uint8_t> d_edges;
  DeviceBuffer<uint8_t> d_out;
  DeviceBuffer<uint8_t> d_rot;
  DeviceBuffer<int16_t> d_sobel_x;
  DeviceBuffer<int16_t> d_sobel_y;
  DeviceBuffer<unsigned int> d_hist;
  DeviceBuffer<uint8_t> d_lut;

  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_h2d = nullptr;
  cudaEvent_t ev_compute = nullptr;
  cudaEvent_t ev_d2h = nullptr;

  bool has_pending = false;
  size_t pending_idx = 0;
  int pending_width = 0;
  int pending_height = 0;
  int pending_channels = 0;
  bool pending_capture = false;
  std::string pending_name;

  void Init() {
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    NPP_CHECK(nppGetStreamContext(&npp_ctx));
    npp_ctx.hStream = stream;
    CUDA_CHECK(cudaStreamGetFlags(stream, &npp_ctx.nStreamFlags));

    d_hist.EnsureCapacity(kHistBins);
    d_lut.EnsureCapacity(kHistBins);

    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_h2d));
    CUDA_CHECK(cudaEventCreate(&ev_compute));
    CUDA_CHECK(cudaEventCreate(&ev_d2h));
  }

  void Destroy() {
    if (ev_start != nullptr) cudaEventDestroy(ev_start);
    if (ev_h2d != nullptr) cudaEventDestroy(ev_h2d);
    if (ev_compute != nullptr) cudaEventDestroy(ev_compute);
    if (ev_d2h != nullptr) cudaEventDestroy(ev_d2h);
    if (stream != nullptr) cudaStreamDestroy(stream);
    ev_start = ev_h2d = ev_compute = ev_d2h = nullptr;
    stream = nullptr;
  }
};

// Computes host summary statistics from completed output buffers.
void ComputeOutputStats(const uint8_t* output, const uint8_t* edges,
                        size_t num_pixels, double* mean_intensity,
                        double* edge_density_pct) {
  uint64_t sum_int = 0;
  uint64_t strong_edges = 0;
  constexpr uint8_t kEdgeThreshold = 64;
  for (size_t i = 0; i < num_pixels; ++i) {
    sum_int += output[i];
    if (edges != nullptr && edges[i] >= kEdgeThreshold) {
      ++strong_edges;
    }
  }
  *mean_intensity =
      static_cast<double>(sum_int) / static_cast<double>(num_pixels);
  *edge_density_pct =
      (edges != nullptr)
          ? (100.0 * static_cast<double>(strong_edges) /
             static_cast<double>(num_pixels))
          : 0.0;
}

void FinalizeSlot(StreamSlot* slot, const PipelineConfig& config,
                  BatchRunSummary* summary) {
  if (!slot->has_pending) {
    return;
  }
  CUDA_CHECK(cudaStreamSynchronize(slot->stream));

  float h2d_ms = 0.0f;
  float compute_ms = 0.0f;
  float d2h_ms = 0.0f;
  float total_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, slot->ev_start, slot->ev_h2d));
  CUDA_CHECK(cudaEventElapsedTime(&compute_ms, slot->ev_h2d, slot->ev_compute));
  CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, slot->ev_compute, slot->ev_d2h));
  CUDA_CHECK(cudaEventElapsedTime(&total_ms, slot->ev_start, slot->ev_d2h));

  const size_t num_pixels = static_cast<size_t>(slot->pending_width) *
                            static_cast<size_t>(slot->pending_height);
  double mean_intensity = 0.0;
  double edge_density_pct = 0.0;
  const uint8_t* edges_ptr =
      (config.mode != PipelineMode::kDenoiseEqualize) ? slot->h_edges.data()
                                                      : nullptr;
  ComputeOutputStats(slot->h_dst.data(), edges_ptr, num_pixels, &mean_intensity,
                     &edge_density_pct);

  ImageProcessMetrics metrics;
  metrics.name = slot->pending_name;
  metrics.width = slot->pending_width;
  metrics.height = slot->pending_height;
  metrics.channels = slot->pending_channels;
  metrics.h2d_ms = static_cast<double>(h2d_ms);
  metrics.compute_ms = static_cast<double>(compute_ms);
  metrics.d2h_ms = static_cast<double>(d2h_ms);
  metrics.total_gpu_ms = static_cast<double>(total_ms);
  metrics.mean_intensity = mean_intensity;
  metrics.edge_density_pct = edge_density_pct;
  summary->per_image[slot->pending_idx] = metrics;
  summary->sum_gpu_ms += metrics.total_gpu_ms;

  if (slot->pending_capture) {
    ProcessedImageResult res;
    res.image_index = slot->pending_idx;
    res.name = slot->pending_name;
    res.width = slot->pending_width;
    res.height = slot->pending_height;
    res.gray_input.assign(slot->h_gray_in.data(),
                          slot->h_gray_in.data() + num_pixels);
    if (config.mode != PipelineMode::kDenoiseEqualize) {
      res.edges.assign(slot->h_edges.data(),
                       slot->h_edges.data() + num_pixels);
    } else {
      res.edges.assign(num_pixels, 0);
    }
    res.output.assign(slot->h_dst.data(), slot->h_dst.data() + num_pixels);
    summary->captured_results.push_back(std::move(res));
  }

  slot->has_pending = false;
}

}  // namespace

bool ParsePipelineMode(const std::string& mode_str, PipelineMode* out_mode) {
  if (out_mode == nullptr) {
    return false;
  }
  if (mode_str == "full") {
    *out_mode = PipelineMode::kFull;
    return true;
  }
  if (mode_str == "edges") {
    *out_mode = PipelineMode::kEdges;
    return true;
  }
  if (mode_str == "denoise_eq") {
    *out_mode = PipelineMode::kDenoiseEqualize;
    return true;
  }
  return false;
}

std::string PipelineModeToString(PipelineMode mode) {
  switch (mode) {
    case PipelineMode::kFull:
      return "full";
    case PipelineMode::kEdges:
      return "edges";
    case PipelineMode::kDenoiseEqualize:
      return "denoise_eq";
  }
  return "full";
}

BatchRunSummary RunGpuBatchPipeline(const std::vector<HostImage>& images,
                                    const PipelineConfig& config,
                                    bool capture_all_for_verify) {
  BatchRunSummary summary;
  if (images.empty()) {
    return summary;
  }

  const int num_streams = std::max(1, std::min(config.num_streams,
                                               static_cast<int>(images.size())));
  const NppiMaskSize gauss_mask =
      (config.gauss_kernel_size == 3) ? NPP_MASK_SIZE_3_X_3 : NPP_MASK_SIZE_5_X_5;
  const bool apply_rotation = std::abs(config.rotation_angle) > 1e-6;

  // Compute maximum image dimensions across the batch so all pinned host and
  // device buffers are pre-allocated once, avoiding mid-batch cudaMalloc syncs.
  size_t max_pixels = 64 * 64;
  size_t max_src_bytes = 64 * 64 * 3;
  for (const HostImage& img : images) {
    max_pixels = std::max(max_pixels, img.num_pixels());
    max_src_bytes = std::max(max_src_bytes, img.data.size());
  }

  std::vector<StreamSlot> slots(num_streams);
  for (int s = 0; s < num_streams; ++s) {
    slots[s].Init();
    slots[s].h_src.EnsureCapacity(max_src_bytes);
    slots[s].h_dst.EnsureCapacity(max_pixels);
    slots[s].h_edges.EnsureCapacity(max_pixels);
    slots[s].h_gray_in.EnsureCapacity(max_pixels);
    slots[s].d_rgb.EnsureCapacity(max_src_bytes);
    slots[s].d_gray.EnsureCapacity(max_pixels);
    slots[s].d_blurred.EnsureCapacity(max_pixels);
    slots[s].d_edges.EnsureCapacity(max_pixels);
    slots[s].d_out.EnsureCapacity(max_pixels);
    slots[s].d_sobel_x.EnsureCapacity(max_pixels);
    slots[s].d_sobel_y.EnsureCapacity(max_pixels);
    if (apply_rotation) {
      slots[s].d_rot.EnsureCapacity(max_pixels);
    }
  }

  // Warm up NPP and custom CUDA kernels on a small 64x64 scratch ROI so lazy
  // library/PTX initialization does not skew the first image's telemetry.
  {
    StreamSlot& wslot = slots[0];
    const NppiSize warm_roi = {64, 64};
    const NppiPoint warm_off = {0, 0};
    const NppiRect warm_rect = {0, 0, 64, 64};
    CUDA_CHECK(cudaMemsetAsync(wslot.d_gray.data(), 128, 64 * 64, wslot.stream));
    NPP_CHECK(nppiFilterGaussBorder_8u_C1R_Ctx(
        wslot.d_gray.data(), 64, warm_roi, warm_off, wslot.d_blurred.data(), 64,
        warm_roi, gauss_mask, NPP_BORDER_REPLICATE, wslot.npp_ctx));
    NPP_CHECK(nppiFilterSobelHorizBorder_8u16s_C1R_Ctx(
        wslot.d_blurred.data(), 64, warm_roi, warm_off, wslot.d_sobel_x.data(),
        64 * static_cast<int>(sizeof(int16_t)), warm_roi, NPP_MASK_SIZE_3_X_3,
        NPP_BORDER_REPLICATE, wslot.npp_ctx));
    NPP_CHECK(nppiFilterSobelVertBorder_8u16s_C1R_Ctx(
        wslot.d_blurred.data(), 64, warm_roi, warm_off, wslot.d_sobel_y.data(),
        64 * static_cast<int>(sizeof(int16_t)), warm_roi, NPP_MASK_SIZE_3_X_3,
        NPP_BORDER_REPLICATE, wslot.npp_ctx));
    SobelMagnitudeKernel<<<16, kBlockSize1D, 0, wslot.stream>>>(
        wslot.d_sobel_x.data(), wslot.d_sobel_y.data(), wslot.d_edges.data(),
        64 * 64);
    if (apply_rotation) {
      NPP_CHECK(nppiRotate_8u_C1R_Ctx(
          wslot.d_blurred.data(), warm_roi, 64, warm_rect, wslot.d_rot.data(),
          64, warm_rect, config.rotation_angle, 0.0, 0.0, NPPI_INTER_LINEAR,
          wslot.npp_ctx));
    }
    CUDA_CHECK(cudaStreamSynchronize(wslot.stream));
  }

  summary.per_image.resize(images.size());

  // Determine evenly spaced sample indices for visual inspection outputs.
  std::vector<bool> should_capture(images.size(), capture_all_for_verify);
  if (!capture_all_for_verify &&
      (config.save_all_outputs || config.save_sample_outputs)) {
    if (config.save_all_outputs) {
      std::fill(should_capture.begin(), should_capture.end(), true);
    } else {
      const int step = std::max(
          1, static_cast<int>(images.size()) / std::max(1, config.max_samples));
      for (size_t i = 0; i < images.size(); i += static_cast<size_t>(step)) {
        should_capture[i] = true;
      }
    }
  }

  const auto batch_start = std::chrono::steady_clock::now();

  for (size_t i = 0; i < images.size(); ++i) {
    StreamSlot& slot = slots[i % static_cast<size_t>(num_streams)];
    FinalizeSlot(&slot, config, &summary);

    const HostImage& img = images[i];
    const int width = img.width;
    const int height = img.height;
    const size_t num_pixels = img.num_pixels();
    const size_t src_bytes = img.data.size();

    slot.h_src.EnsureCapacity(src_bytes);
    slot.h_dst.EnsureCapacity(num_pixels);
    slot.h_edges.EnsureCapacity(num_pixels);
    slot.h_gray_in.EnsureCapacity(num_pixels);

    slot.d_gray.EnsureCapacity(num_pixels);
    slot.d_blurred.EnsureCapacity(num_pixels);
    slot.d_edges.EnsureCapacity(num_pixels);
    slot.d_out.EnsureCapacity(num_pixels);
    slot.d_sobel_x.EnsureCapacity(num_pixels);
    slot.d_sobel_y.EnsureCapacity(num_pixels);
    if (img.channels == 3) {
      slot.d_rgb.EnsureCapacity(src_bytes);
    }
    if (apply_rotation) {
      slot.d_rot.EnsureCapacity(num_pixels);
    }

    std::memcpy(slot.h_src.data(), img.data.data(), src_bytes);

    const int blocks_1d =
        static_cast<int>((num_pixels + kBlockSize1D - 1) / kBlockSize1D);
    const int hist_blocks = std::min(blocks_1d, 256);
    const NppiSize roi_size = {width, height};
    const NppiPoint src_offset = {0, 0};
    const int step_8u = width * static_cast<int>(sizeof(uint8_t));
    const int step_16s = width * static_cast<int>(sizeof(int16_t));

    // Record H2D transfer.
    CUDA_CHECK(cudaEventRecord(slot.ev_start, slot.stream));
    if (img.channels == 3) {
      CUDA_CHECK(cudaMemcpyAsync(slot.d_rgb.data(), slot.h_src.data(),
                                 src_bytes, cudaMemcpyHostToDevice,
                                 slot.stream));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(slot.d_gray.data(), slot.h_src.data(),
                                 num_pixels, cudaMemcpyHostToDevice,
                                 slot.stream));
    }
    CUDA_CHECK(cudaEventRecord(slot.ev_h2d, slot.stream));

    // Stage 1: Convert RGB -> Grayscale on GPU when input is 3-channel.
    if (img.channels == 3) {
      RgbToGrayKernel<<<blocks_1d, kBlockSize1D, 0, slot.stream>>>(
          slot.d_rgb.data(), slot.d_gray.data(), static_cast<int>(num_pixels));
      CUDA_CHECK(cudaGetLastError());
    }

    // Stage 2: NPP Gaussian denoising filter.
    NPP_CHECK(nppiFilterGaussBorder_8u_C1R_Ctx(
        slot.d_gray.data(), step_8u, roi_size, src_offset,
        slot.d_blurred.data(), step_8u, roi_size, gauss_mask,
        NPP_BORDER_REPLICATE, slot.npp_ctx));

    // Stage 3: NPP Sobel X/Y + Custom CUDA gradient magnitude kernel.
    if (config.mode != PipelineMode::kDenoiseEqualize) {
      NPP_CHECK(nppiFilterSobelHorizBorder_8u16s_C1R_Ctx(
          slot.d_blurred.data(), step_8u, roi_size, src_offset,
          slot.d_sobel_x.data(), step_16s, roi_size, NPP_MASK_SIZE_3_X_3,
          NPP_BORDER_REPLICATE, slot.npp_ctx));
      NPP_CHECK(nppiFilterSobelVertBorder_8u16s_C1R_Ctx(
          slot.d_blurred.data(), step_8u, roi_size, src_offset,
          slot.d_sobel_y.data(), step_16s, roi_size, NPP_MASK_SIZE_3_X_3,
          NPP_BORDER_REPLICATE, slot.npp_ctx));
      SobelMagnitudeKernel<<<blocks_1d, kBlockSize1D, 0, slot.stream>>>(
          slot.d_sobel_x.data(), slot.d_sobel_y.data(), slot.d_edges.data(),
          static_cast<int>(num_pixels));
      CUDA_CHECK(cudaGetLastError());
    }

    // Stage 4: Histogram equalization + optional edge blend or pure edge map.
    uint8_t* final_dev_ptr = slot.d_out.data();
    if (config.mode == PipelineMode::kEdges) {
      CUDA_CHECK(cudaMemcpyAsync(slot.d_out.data(), slot.d_edges.data(),
                                 num_pixels, cudaMemcpyDeviceToDevice,
                                 slot.stream));
    } else {
      CUDA_CHECK(cudaMemsetAsync(slot.d_hist.data(), 0,
                                 kHistBins * sizeof(unsigned int),
                                 slot.stream));
      ComputeHistogramKernel<<<hist_blocks, kBlockSize1D, 0, slot.stream>>>(
          slot.d_blurred.data(), slot.d_hist.data(),
          static_cast<int>(num_pixels));
      CUDA_CHECK(cudaGetLastError());

      ComputeCdfLutKernel<<<1, kHistBins, 0, slot.stream>>>(
          slot.d_hist.data(), slot.d_lut.data(), static_cast<int>(num_pixels));
      CUDA_CHECK(cudaGetLastError());

      ApplyLutAndBlendKernel<<<blocks_1d, kBlockSize1D, 0, slot.stream>>>(
          slot.d_blurred.data(), slot.d_edges.data(), slot.d_lut.data(),
          slot.d_out.data(), static_cast<int>(num_pixels),
          config.mode == PipelineMode::kFull, config.edge_blend_alpha);
      CUDA_CHECK(cudaGetLastError());
    }

    // Stage 5: Optional NPP geometric rotation centered on the image canvas.
    if (apply_rotation) {
      const NppiRect roi_rect = {0, 0, width, height};
      double quad[4][2] = {};
      NPP_CHECK(nppiGetRotateQuad(roi_rect, quad, config.rotation_angle, 0.0,
                                  0.0));
      const double quad_cx = 0.5 * (quad[0][0] + quad[2][0]);
      const double quad_cy = 0.5 * (quad[0][1] + quad[2][1]);
      const double shift_x = 0.5 * static_cast<double>(width - 1) - quad_cx;
      const double shift_y = 0.5 * static_cast<double>(height - 1) - quad_cy;

      CUDA_CHECK(cudaMemsetAsync(slot.d_rot.data(), 0, num_pixels, slot.stream));
      NPP_CHECK(nppiRotate_8u_C1R_Ctx(
          final_dev_ptr, roi_size, step_8u, roi_rect, slot.d_rot.data(),
          step_8u, roi_rect, config.rotation_angle, shift_x, shift_y,
          NPPI_INTER_LINEAR, slot.npp_ctx));
      final_dev_ptr = slot.d_rot.data();
    }

    CUDA_CHECK(cudaEventRecord(slot.ev_compute, slot.stream));

    // Stage 6: Asynchronous D2H transfer back to pinned host memory.
    CUDA_CHECK(cudaMemcpyAsync(slot.h_dst.data(), final_dev_ptr, num_pixels,
                               cudaMemcpyDeviceToHost, slot.stream));
    if (config.mode != PipelineMode::kDenoiseEqualize) {
      CUDA_CHECK(cudaMemcpyAsync(slot.h_edges.data(), slot.d_edges.data(),
                                 num_pixels, cudaMemcpyDeviceToHost,
                                 slot.stream));
    }
    if (should_capture[i]) {
      CUDA_CHECK(cudaMemcpyAsync(slot.h_gray_in.data(), slot.d_gray.data(),
                                 num_pixels, cudaMemcpyDeviceToHost,
                                 slot.stream));
    }
    CUDA_CHECK(cudaEventRecord(slot.ev_d2h, slot.stream));

    slot.has_pending = true;
    slot.pending_idx = i;
    slot.pending_width = width;
    slot.pending_height = height;
    slot.pending_channels = img.channels;
    slot.pending_capture = should_capture[i];
    slot.pending_name = img.name;

    summary.total_megapixels +=
        static_cast<double>(num_pixels) / 1000000.0;
  }

  // Drain all remaining in-flight CUDA streams.
  for (int s = 0; s < num_streams; ++s) {
    FinalizeSlot(&slots[s], config, &summary);
    slots[s].Destroy();
  }

  std::sort(summary.captured_results.begin(), summary.captured_results.end(),
            [](const ProcessedImageResult& a, const ProcessedImageResult& b) {
              return a.image_index < b.image_index;
            });

  const auto batch_end = std::chrono::steady_clock::now();
  summary.images_processed = static_cast<int>(images.size());
  summary.wall_batch_ms =
      std::chrono::duration<double, std::milli>(batch_end - batch_start).count();
  summary.throughput_mpix_per_sec =
      (summary.wall_batch_ms > 0.0)
          ? (summary.total_megapixels / (summary.wall_batch_ms / 1000.0))
          : 0.0;

  return summary;
}

}  // namespace cuda_batch
