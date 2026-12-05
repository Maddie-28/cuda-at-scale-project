# CUDA at Scale: Multi-Stream Batch Image Processing Pipeline

A GPU-accelerated batch image processing pipeline built in C++17 and CUDA/NPP for the **CUDA at Scale for the Enterprise** independent project. In a single execution, the pipeline processes **142 real images (82.77 Megapixels)**—combining **87 standard images (≤ 512×512)** and **55 large images (≥ 1024×1024)** from the USC-SIPI Image Database—using **NVIDIA Performance Primitives (NPP)** alongside **custom CUDA kernels** across concurrent CUDA streams.

---

## Architecture & GPU Pipeline

Each image is dispatched round-robin across a configurable pool of non-blocking CUDA streams (`cudaStreamNonBlocking`) backed by pre-allocated page-locked (`cudaMallocHost`) host buffers and reusable device buffers (`cudaMalloc`):

```text
Host Disk (FreeImage)
  │
  ▼  Pinned Staging (cudaMallocHost) + Async H2D (cudaMemcpyAsync)
┌─────────────────────────────────────────────────────────────────────────┐
│                    Per-Stream GPU Pipeline (N Streams)                  │
│                                                                         │
│  1. Custom Kernel : RgbToGrayKernel (coalesced RGB -> Y luminance)      │
│  2. NPP Filter    : nppiFilterGaussBorder_8u_C1R_Ctx (3x3 / 5x5 denoise)│
│  3. NPP Sobel     : nppiFilterSobelHorizBorder_8u16s_C1R_Ctx            │
│                     nppiFilterSobelVertBorder_8u16s_C1R_Ctx             │
│  4. Custom Kernel : SobelMagnitudeKernel (hypot(Gx, Gy) -> uint8 edges) │
│  5. Custom Kernel : ComputeHistogramKernel (256-bin __shared__ atomics) │
│  6. Custom Kernel : ComputeCdfLutKernel (on-GPU inclusive scan -> LUT)  │
│  7. Custom Kernel : ApplyLutAndBlendKernel (__shared__ LUT + edge blend)│
│  8. Optional NPP  : nppiRotate_8u_C1R_Ctx (centered bilinear rotation)  │
└─────────────────────────────────────────────────────────────────────────┘
  │
  ▼  Async D2H (cudaMemcpyAsync) -> Host Stats + CSV Telemetry + PNG Samples
```

### Processing Modes (`--mode`)
- `full` *(default)*: RGB→Gray → Gaussian Denoising → Sobel Edge Magnitude → On-GPU Histogram Equalization → Edge-Enhanced Blend (+ optional NPP rotation).
- `edges`: RGB→Gray → Gaussian Denoising → Sobel Edge Magnitude (+ optional NPP rotation).
- `denoise_eq`: RGB→Gray → Gaussian Denoising → On-GPU Histogram Equalization (+ optional NPP rotation).

---

## Dataset

The project uses real imagery totaling **142 images (82.77 MP)** in a single batch:
- **USC-SIPI Image Database** (`scripts/download_data.sh`):
  - `misc` (44 images: 256×256, 512×512, 1024×1024)
  - `textures` (64 images: 512×512, 1024×1024)
  - `aerials` (33+ images including 20+ large 1024×1024 aerial scenes)
- **Template Sample** (`data/Lena.png`, 1666×1250)

Raw USC-SIPI archives/directories under `data/sipi/` are excluded from Git via `.gitignore` and fetched automatically by `scripts/download_data.sh` (or `./run.sh`). Execution logs, per-image CSV telemetry, and sample visual comparisons are committed under `results/`.

---

## Code Organization

```text
.
├── bin/                    # Compiled executable (cuda_batch_processor)
├── data/                   # Input dataset (Lena.png + downloaded sipi/)
├── include/
│   ├── cpu_reference.h     # Single-threaded CPU reference & verification metrics
│   ├── cuda_utils.h        # CUDA_CHECK / NPP_CHECK macros & RAII buffer wrappers
│   ├── gpu_pipeline.cuh    # Multi-stream NPP + CUDA kernel pipeline interface
│   └── image_io.h          # FreeImage multi-format loader & PNG/comparison writer
├── lib/                    # External library placeholder (template layout)
├── results/                # Committed proof-of-execution logs, CSVs, and sample PNGs
│   ├── execution.log       # Full 142-image run + CPU verification output
│   ├── metrics.csv         # Per-image GPU H2D, compute, D2H, and image stats
│   └── samples/            # Processed PNGs and 3-panel side-by-side comparisons
├── scripts/
│   └── download_data.sh    # Downloads & extracts USC-SIPI misc, textures, aerials
├── src/
│   ├── cpu_reference.cc    # CPU reference implementation (Gaussian, Sobel, HistEq)
│   ├── gpu_pipeline.cu     # CUDA kernels & stream-ordered NPP orchestration
│   ├── image_io.cc         # FreeImage I/O & comparison montage generation
│   └── main.cc             # CLI argument parser, timing, and reporting
├── INSTALL                 # OS-specific dependency & build instructions
├── Makefile                # Multi-architecture NVCC + C++17 build configuration
└── run.sh                  # End-to-end download, build, batch run, and verify script
```

---

## Building & Running

See [INSTALL](INSTALL) for prerequisite packages (`nvidia-cuda-toolkit`, `libfreeimage-dev`, `libtiff-dev`, `g++`).

### Quick Start
```bash
# Build and run the full 142-image batch pipeline + CPU verification
./run.sh
```

### Manual Build & CLI Usage
```bash
make -j$(nproc)
./bin/cuda_batch_processor --help
```

#### CLI Options
| Flag | Description | Default |
|---|---|---|
| `--input <path>` | Input directory or single image file | `data` |
| `--output <dir>` | Output directory for telemetry CSV and sample PNGs | `results` |
| `--mode <mode>` | Pipeline mode: `full`, `edges`, or `denoise_eq` | `full` |
| `--gauss-size <3\|5>` | NPP Gaussian blur kernel size | `5` |
| `--streams <N>` | Number of concurrent CUDA streams (`1..32`) | `4` |
| `--angle <deg>` | Optional NPP centered bilinear rotation angle | `0` |
| `--alpha <0..1>` | Edge overlay blend weight in `full` mode | `0.35` |
| `--max-images <N>` | Limit number of images processed | all |
| `--max-samples <N>` | Number of visual comparison PNGs to save | `12` |
| `--save-all` | Save processed PNG output for every image | off |
| `--no-samples` | Disable saving visual sample PNGs | off |
| `--benchmark` | Run single-threaded CPU reference for speedup | off |
| `--verify` | Verify GPU output against CPU reference (MAE & PSNR) | off |
| `--csv <file>` | Custom path for per-image CSV telemetry | `<output>/metrics.csv` |

#### Example Invocations
```bash
# Full 142-image benchmark with 4 CUDA streams (no disk sample writes)
./bin/cuda_batch_processor --input data --mode full --streams 4 --no-samples --benchmark

# Edge-only extraction with 25-degree NPP rotation
./bin/cuda_batch_processor --input data --output results_rot --mode edges --angle 25 --max-samples 6
```

---

## Experimental Results

Measured on **NVIDIA GeForce RTX 4050 Laptop GPU** (SM 8.9, 20 SMs, 5.69 GiB VRAM, CUDA Driver 13.5, CUDA Runtime 12.4, NPP 12.2.5) across **142 images (82.77 MP)**:

### Production Batch Run (`./run.sh`)
- **Dataset**: 142 images (87 images ≤ 512px, 55 images ≥ 1024px, 82.77 MP total)
- **GPU Batch Wall Time** (`--streams 4 --max-samples 12 --benchmark`): **155.79 ms** (Sum stream event time: **56.06 ms**)
- **GPU Throughput**: **531.31 MP/s**
- **Single-Threaded CPU Wall Time**: **5506.40 ms** (**15.03 MP/s**)
- **End-to-End GPU Speedup**: **35.34×**
- **CPU Verification (`--verify`)**: **MAE = 1.7793** (0–255 scale), **Min PSNR = 28.56 dB** across all 142 images

### Multi-Stream Scaling (`--no-samples --benchmark`)
| CUDA Streams | GPU Wall Time (ms) | Sum Stream Event Time (ms) | GPU Throughput (MP/s) | CPU Reference (ms) | GPU Speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 196.59 | 52.20 | 421.04 | 5543.32 | 28.20× |
| 2 | 141.10 | 50.17 | 586.63 | 5387.72 | 38.18× |
| 4 | **64.00** | 52.74 | **1293.43** | 2268.80 | **35.45×** |
| 8 | 65.07 | 59.54 | 1272.08 | 2257.94 | 34.70× |

*Note: Scaling peaks at 4 concurrent streams (**1.29 Gigapixels/sec**), where H2D/compute/D2H transfers saturate the PCIe copy engine and SM occupancy; adding 8 streams introduces slight scheduling overhead.*

---

## Key Challenges & Lessons Learned

1. **Eliminating Mid-Batch `cudaMalloc` Implicit Synchronizations**: Allocating device buffers lazily per image caused `cudaMalloc` to stall concurrent streams whenever a larger image appeared mid-batch (`554 ms` wall time initially). Pre-scanning batch dimensions and sizing each stream's `DeviceBuffer` and `PinnedBuffer` once upfront reduced GPU batch wall time to `64–155 ms`.
2. **NPP Lazy Module Initialization Overhead**: Profiling per-image CUDA events showed the first image originally paid a ~63 ms compute penalty while NPP initialized its internal kernels. Adding a 64×64 warm-up pass before timing eliminated the cold-start spike.
3. **On-Device Histogram Equalization with Shared-Memory Privatization**: Rather than copying 256-bin histograms back to the CPU to compute CDFs, keeping `ComputeHistogramKernel` (block-local `__shared__` atomics), `ComputeCdfLutKernel` (256-thread on-GPU scan), and `ApplyLutAndBlendKernel` completely resident on the device avoided extra host-device synchronization per image.
4. **Matching NPP's Gaussian Formula**: NPP's `nppiFilterGaussBorder` uses $\sigma = 0.4 + (\text{mask\_width}/2) \times 0.6$ (`1.6` for 5×5) rather than binomial `[1, 4, 6, 4, 1]` weights (`MAE` dropped from `3.52` to `1.78` once the CPU reference matched NPP's $\sigma$).
5. **Toolchain ABI Compatibility**: Linking with `g++` (GCC 15) rather than `nvcc`'s default host compiler (`g++-13`) resolved `CXXABI_1.3.15` symbol mismatches against system `libfreeimage` / `libIlmThread`.
