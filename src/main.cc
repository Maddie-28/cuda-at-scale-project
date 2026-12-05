#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "cpu_reference.h"
#include "cuda_utils.h"
#include "gpu_pipeline.cuh"
#include "image_io.h"

namespace fs = std::filesystem;

namespace {

struct CliOptions {
  std::string input_path = "data";
  std::string output_dir = "results";
  std::string csv_path;
  cuda_batch::PipelineConfig pipeline;
  int max_images = 0;  // 0 means process all discovered images.
  bool run_benchmark = false;
  bool verify_cpu = false;
  int verify_limit = 0;  // 0 means verify all images when --verify is set.
};

void PrintUsage(const char* prog_name) {
  std::cout
      << "Usage: " << prog_name << " [options]\n\n"
      << "CUDA at Scale Batch Image Processing Pipeline (NPP + Custom Kernels)\n\n"
      << "Options:\n"
      << "  --input <path>        Input directory or image file (default: data)\n"
      << "  --output <dir>        Output directory for samples & CSV (default: results)\n"
      << "  --mode <mode>         Pipeline mode: full | edges | denoise_eq (default: full)\n"
      << "  --gauss-size <3|5>    Gaussian blur kernel size (default: 5)\n"
      << "  --streams <N>         Number of concurrent CUDA streams (default: 4)\n"
      << "  --angle <deg>         Optional NPP rotation angle in degrees (default: 0)\n"
      << "  --alpha <0..1>        Edge blend weight in 'full' mode (default: 0.35)\n"
      << "  --max-images <N>      Limit number of images processed (default: all)\n"
      << "  --max-samples <N>     Number of visual comparison PNGs to save (default: 12)\n"
      << "  --save-all            Save processed PNG output for every image\n"
      << "  --no-samples          Skip saving visual sample PNGs\n"
      << "  --benchmark           Run single-threaded CPU reference for speedup comparison\n"
      << "  --verify              Verify GPU outputs against CPU reference (MAE & PSNR)\n"
      << "  --csv <file>          Custom path for per-image CSV telemetry\n"
      << "  -h, --help            Show this help message\n";
}

bool ParseIntArg(const std::string& val, int* out) {
  try {
    size_t pos = 0;
    const int parsed = std::stoi(val, &pos);
    if (pos != val.size()) {
      return false;
    }
    *out = parsed;
    return true;
  } catch (...) {
    return false;
  }
}

bool ParseDoubleArg(const std::string& val, double* out) {
  try {
    size_t pos = 0;
    const double parsed = std::stod(val, &pos);
    if (pos != val.size()) {
      return false;
    }
    *out = parsed;
    return true;
  } catch (...) {
    return false;
  }
}

bool ParseCliArgs(int argc, char* argv[], CliOptions* opts, bool* show_help) {
  *show_help = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](const std::string& flag) -> const char* {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for option: " << flag << "\n";
        return nullptr;
      }
      return argv[++i];
    };

    if (arg == "-h" || arg == "--help") {
      *show_help = true;
      return true;
    } else if (arg == "--input") {
      const char* val = need_value(arg);
      if (val == nullptr) return false;
      opts->input_path = val;
    } else if (arg == "--output") {
      const char* val = need_value(arg);
      if (val == nullptr) return false;
      opts->output_dir = val;
      opts->pipeline.output_dir = val;
    } else if (arg == "--mode") {
      const char* val = need_value(arg);
      if (val == nullptr) return false;
      if (!cuda_batch::ParsePipelineMode(val, &opts->pipeline.mode)) {
        std::cerr << "Invalid --mode '" << val
                  << "'. Expected full, edges, or denoise_eq.\n";
        return false;
      }
    } else if (arg == "--gauss-size") {
      const char* val = need_value(arg);
      if (val == nullptr) return false;
      int k = 0;
      if (!ParseIntArg(val, &k) || (k != 3 && k != 5)) {
        std::cerr << "Invalid --gauss-size '" << val << "'. Must be 3 or 5.\n";
        return false;
      }
      opts->pipeline.gauss_kernel_size = k;
    } else if (arg == "--streams") {
      const char* val = need_value(arg);
      if (val == nullptr) return false;
      int s = 0;
      if (!ParseIntArg(val, &s) || s < 1 || s > 32) {
        std::cerr << "Invalid --streams '" << val << "'. Must be in 1..32.\n";
        return false;
      }
      opts->pipeline.num_streams = s;
    } else if (arg == "--angle") {
      const char* val = need_value(arg);
      if (val == nullptr) return false;
      if (!ParseDoubleArg(val, &opts->pipeline.rotation_angle)) {
        std::cerr << "Invalid --angle '" << val << "'.\n";
        return false;
      }
    } else if (arg == "--alpha") {
      const char* val = need_value(arg);
      if (val == nullptr) return false;
      double alpha = 0.0;
      if (!ParseDoubleArg(val, &alpha) || alpha < 0.0 || alpha > 1.0) {
        std::cerr << "Invalid --alpha '" << val << "'. Must be in [0, 1].\n";
        return false;
      }
      opts->pipeline.edge_blend_alpha = static_cast<float>(alpha);
    } else if (arg == "--max-images") {
      const char* val = need_value(arg);
      if (val == nullptr) return false;
      if (!ParseIntArg(val, &opts->max_images) || opts->max_images < 1) {
        std::cerr << "Invalid --max-images '" << val << "'.\n";
        return false;
      }
    } else if (arg == "--max-samples") {
      const char* val = need_value(arg);
      if (val == nullptr) return false;
      if (!ParseIntArg(val, &opts->pipeline.max_samples) ||
          opts->pipeline.max_samples < 0) {
        std::cerr << "Invalid --max-samples '" << val << "'.\n";
        return false;
      }
    } else if (arg == "--save-all") {
      opts->pipeline.save_all_outputs = true;
    } else if (arg == "--no-samples") {
      opts->pipeline.save_sample_outputs = false;
    } else if (arg == "--benchmark") {
      opts->run_benchmark = true;
    } else if (arg == "--verify") {
      opts->verify_cpu = true;
      opts->run_benchmark = true;
    } else if (arg == "--csv") {
      const char* val = need_value(arg);
      if (val == nullptr) return false;
      opts->csv_path = val;
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      return false;
    }
  }

  if (opts->csv_path.empty()) {
    opts->csv_path = (fs::path(opts->output_dir) / "metrics.csv").string();
  }
  return true;
}

bool WriteMetricsCsv(const std::string& csv_path,
                     const cuda_batch::BatchRunSummary& summary) {
  fs::create_directories(fs::path(csv_path).parent_path());
  std::ofstream out(csv_path);
  if (!out.is_open()) {
    std::cerr << "Failed to open CSV file for writing: " << csv_path << "\n";
    return false;
  }

  out << "index,image_name,width,height,channels,megapixels,h2d_ms,compute_ms,"
         "d2h_ms,total_gpu_ms,mean_intensity,edge_density_pct\n";
  out << std::fixed << std::setprecision(4);
  for (size_t i = 0; i < summary.per_image.size(); ++i) {
    const auto& m = summary.per_image[i];
    const double mpix =
        static_cast<double>(m.width) * static_cast<double>(m.height) / 1000000.0;
    out << i << "," << m.name << "," << m.width << "," << m.height << ","
        << m.channels << "," << mpix << "," << m.h2d_ms << "," << m.compute_ms
        << "," << m.d2h_ms << "," << m.total_gpu_ms << "," << m.mean_intensity
        << "," << m.edge_density_pct << "\n";
  }
  return true;
}

}  // namespace

int main(int argc, char* argv[]) {
  CliOptions opts;
  bool show_help = false;
  if (!ParseCliArgs(argc, argv, &opts, &show_help)) {
    PrintUsage(argv[0]);
    return EXIT_FAILURE;
  }
  if (show_help) {
    PrintUsage(argv[0]);
    return EXIT_SUCCESS;
  }

  try {
    cuda_batch::FreeImageGuard fi_guard;
    cuda_batch::PrintDeviceAndNppInfo();

    std::vector<std::string> image_paths =
        cuda_batch::DiscoverImages(opts.input_path);
    if (image_paths.empty()) {
      std::cerr << "No supported images found under: " << opts.input_path
                << "\n";
      return EXIT_FAILURE;
    }
    if (opts.max_images > 0 &&
        static_cast<size_t>(opts.max_images) < image_paths.size()) {
      image_paths.resize(static_cast<size_t>(opts.max_images));
    }

    std::cout << "\nDiscovered " << image_paths.size()
              << " images under '" << opts.input_path << "'.\n";
    std::cout << "Configuration: mode="
              << cuda_batch::PipelineModeToString(opts.pipeline.mode)
              << ", gauss=" << opts.pipeline.gauss_kernel_size << "x"
              << opts.pipeline.gauss_kernel_size
              << ", streams=" << opts.pipeline.num_streams
              << ", angle=" << opts.pipeline.rotation_angle << " deg\n";

    // Phase 1: Load dataset images into host memory.
    const auto load_start = std::chrono::steady_clock::now();
    std::vector<cuda_batch::HostImage> images;
    images.reserve(image_paths.size());
    size_t small_count = 0;
    size_t large_count = 0;
    for (const std::string& path : image_paths) {
      cuda_batch::HostImage img;
      if (cuda_batch::LoadImage(path, &img)) {
        if (img.width >= 1024 || img.height >= 1024) {
          ++large_count;
        } else {
          ++small_count;
        }
        images.push_back(std::move(img));
      }
    }
    const auto load_end = std::chrono::steady_clock::now();
    const double load_ms =
        std::chrono::duration<double, std::milli>(load_end - load_start).count();

    if (images.empty()) {
      std::cerr << "Failed to load any images.\n";
      return EXIT_FAILURE;
    }

    std::cout << "Loaded " << images.size() << " images (" << small_count
              << " standard <=512px, " << large_count << " large >=1024px) in "
              << std::fixed << std::setprecision(2) << load_ms << " ms.\n";

    // Phase 2: Warm up CUDA context on a tiny dummy allocation/sync so batch
    // timing reflects steady-state runtime rather than driver init overhead.
    {
      void* warmup_ptr = nullptr;
      CUDA_CHECK(cudaMalloc(&warmup_ptr, 256));
      CUDA_CHECK(cudaFree(warmup_ptr));
      CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Phase 3: Run multi-stream GPU batch pipeline.
    const bool capture_all = opts.verify_cpu;
    const cuda_batch::BatchRunSummary gpu_summary =
        cuda_batch::RunGpuBatchPipeline(images, opts.pipeline, capture_all);

    std::cout << "\n=== GPU Batch Processing Summary ===\n"
              << "  Images Processed : " << gpu_summary.images_processed << "\n"
              << "  Total Pixels     : " << std::fixed << std::setprecision(2)
              << gpu_summary.total_megapixels << " MP\n"
              << "  GPU Wall Time    : " << gpu_summary.wall_batch_ms
              << " ms\n"
              << "  Sum Stream Time  : " << gpu_summary.sum_gpu_ms << " ms\n"
              << "  GPU Throughput   : " << gpu_summary.throughput_mpix_per_sec
              << " MP/s\n";

    // Phase 4: Optional CPU reference benchmark & verification.
    if (opts.run_benchmark) {
      std::cout << "\nRunning single-threaded CPU reference benchmark...\n";
      const cuda_batch::CpuBenchmarkSummary cpu_summary =
          cuda_batch::RunCpuReferenceBenchmark(
              images, opts.pipeline,
              opts.verify_cpu ? &gpu_summary.captured_results : nullptr,
              opts.verify_limit);
      const double speedup =
          (gpu_summary.wall_batch_ms > 0.0)
              ? (cpu_summary.wall_cpu_ms / gpu_summary.wall_batch_ms)
              : 0.0;
      std::cout << "=== CPU vs GPU Benchmark ===\n"
                << "  CPU Images       : " << cpu_summary.images_benchmarked
                << "\n"
                << "  CPU Wall Time    : " << std::fixed << std::setprecision(2)
                << cpu_summary.wall_cpu_ms << " ms\n"
                << "  CPU Throughput   : " << cpu_summary.throughput_mpix_per_sec
                << " MP/s\n"
                << "  GPU Speedup      : " << speedup << "x\n";
      if (opts.verify_cpu) {
        std::cout << "  Verification MAE : " << std::setprecision(4)
                  << cpu_summary.mean_abs_error << " (0..255 scale)\n"
                  << "  Min PSNR         : " << std::setprecision(2)
                  << cpu_summary.min_psnr_db << " dB\n";
      }
    }

    // Phase 5: Save CSV telemetry and visual sample outputs.
    const auto save_start = std::chrono::steady_clock::now();
    if (WriteMetricsCsv(opts.csv_path, gpu_summary)) {
      std::cout << "\nSaved per-image telemetry CSV: " << opts.csv_path << "\n";
    }

    const fs::path samples_dir = fs::path(opts.output_dir) / "samples";
    size_t saved_count = 0;
    if (opts.pipeline.save_all_outputs || opts.pipeline.save_sample_outputs) {
      const size_t total_captured = gpu_summary.captured_results.size();
      const size_t sample_step =
          (!opts.pipeline.save_all_outputs && opts.pipeline.max_samples > 0 &&
           total_captured > static_cast<size_t>(opts.pipeline.max_samples))
              ? (total_captured / static_cast<size_t>(opts.pipeline.max_samples))
              : 1;

      for (size_t i = 0; i < total_captured; i += sample_step) {
        if (!opts.pipeline.save_all_outputs &&
            saved_count >= static_cast<size_t>(opts.pipeline.max_samples)) {
          break;
        }
        const auto& res = gpu_summary.captured_results[i];
        std::ostringstream prefix;
        prefix << std::setw(3) << std::setfill('0') << res.image_index << "_"
               << res.name;
        const fs::path out_png =
            samples_dir / (prefix.str() + "_processed.png");
        const fs::path cmp_png =
            samples_dir / (prefix.str() + "_comparison.png");

        cuda_batch::SavePng(out_png.string(), res.output.data(), res.width,
                            res.height, 1);
        if (!opts.pipeline.save_all_outputs ||
            saved_count < static_cast<size_t>(opts.pipeline.max_samples)) {
          cuda_batch::SaveComparisonPng(
              cmp_png.string(), res.gray_input.data(), res.edges.data(),
              res.output.data(), res.width, res.height);
        }
        ++saved_count;
      }
      std::cout << "Saved " << saved_count << " visual sample output(s) to '"
                << samples_dir.string() << "'.\n";
    }
    const auto save_end = std::chrono::steady_clock::now();
    const double save_ms =
        std::chrono::duration<double, std::milli>(save_end - save_start).count();
    std::cout << "Disk Save Time   : " << std::fixed << std::setprecision(2)
              << save_ms << " ms\n";

    return EXIT_SUCCESS;
  } catch (const std::exception& ex) {
    std::cerr << "Fatal error: " << ex.what() << "\n";
    return EXIT_FAILURE;
  }
}
