#ifndef CUDA_BATCH_PROCESSOR_CPU_REFERENCE_H_
#define CUDA_BATCH_PROCESSOR_CPU_REFERENCE_H_

#include <cstdint>
#include <vector>

#include "gpu_pipeline.cuh"
#include "image_io.h"

namespace cuda_batch {

// Summary of CPU reference execution and GPU-vs-CPU accuracy comparison.
struct CpuBenchmarkSummary {
  int images_benchmarked = 0;
  double total_megapixels = 0.0;
  double wall_cpu_ms = 0.0;
  double throughput_mpix_per_sec = 0.0;
  double mean_abs_error = 0.0;
  double min_psnr_db = 0.0;
};

// Runs the single-threaded CPU reference pipeline on `max_images` images
// (or all images if max_images <= 0) and optionally compares against GPU
// captured outputs.
CpuBenchmarkSummary RunCpuReferenceBenchmark(
    const std::vector<HostImage>& images, const PipelineConfig& config,
    const std::vector<ProcessedImageResult>* gpu_results, int max_images);

}  // namespace cuda_batch

#endif  // CUDA_BATCH_PROCESSOR_CPU_REFERENCE_H_
