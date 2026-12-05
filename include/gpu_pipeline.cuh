#ifndef CUDA_BATCH_PROCESSOR_GPU_PIPELINE_CUH_
#define CUDA_BATCH_PROCESSOR_GPU_PIPELINE_CUH_

#include <cstdint>
#include <string>
#include <vector>

#include "image_io.h"

namespace cuda_batch {

// Processing mode selected via CLI.
enum class PipelineMode {
  kFull,            // Gray -> Gauss -> Sobel Edges + Histogram Eq (+ Rotate)
  kEdges,           // Gray -> Gauss -> Sobel Edge Magnitude (+ Rotate)
  kDenoiseEqualize  // Gray -> Gauss -> Histogram Equalization (+ Rotate)
};

// Configuration options for the GPU batch pipeline.
struct PipelineConfig {
  PipelineMode mode = PipelineMode::kFull;
  int gauss_kernel_size = 5;     // 3 or 5
  int num_streams = 4;           // CUDA stream pool size
  double rotation_angle = 0.0;   // Optional NPP rotation angle in degrees
  float edge_blend_alpha = 0.35f;  // Blend weight for edge overlay in kFull
  bool save_all_outputs = false;
  bool save_sample_outputs = true;
  int max_samples = 12;
  std::string output_dir = "results";
};

// Per-image GPU execution telemetry.
struct ImageProcessMetrics {
  std::string name;
  int width = 0;
  int height = 0;
  int channels = 0;
  double h2d_ms = 0.0;
  double compute_ms = 0.0;
  double d2h_ms = 0.0;
  double total_gpu_ms = 0.0;
  double mean_intensity = 0.0;
  double edge_density_pct = 0.0;
};

// Outputs captured for CPU verification or visual sample inspection.
struct ProcessedImageResult {
  size_t image_index = 0;
  std::string name;
  int width = 0;
  int height = 0;
  std::vector<uint8_t> gray_input;
  std::vector<uint8_t> edges;
  std::vector<uint8_t> output;
};

// Aggregate batch statistics across all processed images.
struct BatchRunSummary {
  int images_processed = 0;
  double total_megapixels = 0.0;
  double wall_batch_ms = 0.0;
  double sum_gpu_ms = 0.0;
  double throughput_mpix_per_sec = 0.0;
  std::vector<ImageProcessMetrics> per_image;
  std::vector<ProcessedImageResult> captured_results;
};

// Parses a pipeline mode string ("full", "edges", "denoise_eq").
bool ParsePipelineMode(const std::string& mode_str, PipelineMode* out_mode);

// Returns the canonical string representation of a PipelineMode.
std::string PipelineModeToString(PipelineMode mode);

// Executes the multi-stream CUDA + NPP batch pipeline over `images`.
BatchRunSummary RunGpuBatchPipeline(const std::vector<HostImage>& images,
                                    const PipelineConfig& config,
                                    bool capture_all_for_verify);

}  // namespace cuda_batch

#endif  // CUDA_BATCH_PROCESSOR_GPU_PIPELINE_CUH_
