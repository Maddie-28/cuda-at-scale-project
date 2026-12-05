#include "image_io.h"

#include <FreeImage.h>
#include <tiffio.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;

namespace cuda_batch {

namespace {

bool IsSupportedExtension(const fs::path& path) {
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return ext == ".tif" || ext == ".tiff" || ext == ".png" || ext == ".jpg" ||
         ext == ".jpeg" || ext == ".pgm" || ext == ".ppm" || ext == ".bmp";
}

void FreeImageMessageHandler(FREE_IMAGE_FORMAT /*fif*/,
                             const char* /*message*/) {
  // Suppress noisy non-fatal EXIF/TIFF unknown tag warnings from legacy datasets.
}

}  // namespace

FreeImageGuard::FreeImageGuard() {
  TIFFSetWarningHandler(nullptr);
  FreeImage_Initialise(FALSE);
  FreeImage_SetOutputMessage(FreeImageMessageHandler);
}

FreeImageGuard::~FreeImageGuard() { FreeImage_DeInitialise(); }

std::vector<std::string> DiscoverImages(const std::string& input_path) {
  std::vector<std::string> files;
  const fs::path root(input_path);
  if (!fs::exists(root)) {
    return files;
  }

  if (fs::is_regular_file(root)) {
    if (IsSupportedExtension(root)) {
      files.push_back(root.string());
    }
    return files;
  }

  for (const auto& entry : fs::recursive_directory_iterator(root)) {
    if (entry.is_regular_file() && IsSupportedExtension(entry.path())) {
      files.push_back(entry.path().string());
    }
  }
  std::sort(files.begin(), files.end());
  return files;
}

bool LoadImage(const std::string& file_path, HostImage* out_image) {
  if (out_image == nullptr) {
    return false;
  }

  FREE_IMAGE_FORMAT fif = FreeImage_GetFileType(file_path.c_str(), 0);
  if (fif == FIF_UNKNOWN) {
    fif = FreeImage_GetFIFFromFilename(file_path.c_str());
  }
  if (fif == FIF_UNKNOWN || !FreeImage_FIFSupportsReading(fif)) {
    std::cerr << "Unsupported image format: " << file_path << "\n";
    return false;
  }

  FIBITMAP* raw_dib = FreeImage_Load(fif, file_path.c_str(), 0);
  if (raw_dib == nullptr) {
    std::cerr << "Failed to load image: " << file_path << "\n";
    return false;
  }

  const FREE_IMAGE_TYPE img_type = FreeImage_GetImageType(raw_dib);
  const unsigned int bpp = FreeImage_GetBPP(raw_dib);
  const FREE_IMAGE_COLOR_TYPE color_type = FreeImage_GetColorType(raw_dib);

  FIBITMAP* work_dib = raw_dib;
  int target_channels = 3;

  if (img_type == FIT_BITMAP && color_type == FIC_MINISBLACK && bpp == 8) {
    target_channels = 1;
  } else if (img_type == FIT_BITMAP && bpp <= 8 && color_type == FIC_MINISBLACK) {
    work_dib = FreeImage_ConvertTo8Bits(raw_dib);
    target_channels = 1;
  } else {
    if (img_type != FIT_BITMAP) {
      FIBITMAP* tmp = FreeImage_ConvertToStandardType(raw_dib, TRUE);
      if (tmp != nullptr) {
        work_dib = FreeImage_ConvertTo24Bits(tmp);
        FreeImage_Unload(tmp);
      }
    } else if (bpp != 24) {
      work_dib = FreeImage_ConvertTo24Bits(raw_dib);
    }
    target_channels = 3;
  }

  if (work_dib == nullptr) {
    FreeImage_Unload(raw_dib);
    std::cerr << "Failed to convert image: " << file_path << "\n";
    return false;
  }

  const int width = static_cast<int>(FreeImage_GetWidth(work_dib));
  const int height = static_cast<int>(FreeImage_GetHeight(work_dib));

  out_image->path = file_path;
  out_image->name = fs::path(file_path).stem().string();
  out_image->width = width;
  out_image->height = height;
  out_image->channels = target_channels;
  out_image->data.resize(static_cast<size_t>(width) * height * target_channels);

  // FreeImage stores scanlines bottom-up; flip vertically to top-down and
  // convert BGR -> RGB for 3-channel images.
  for (int y = 0; y < height; ++y) {
    const uint8_t* src_row = FreeImage_GetScanLine(work_dib, height - 1 - y);
    uint8_t* dst_row = out_image->data.data() +
                       static_cast<size_t>(y) * width * target_channels;
    if (target_channels == 1) {
      std::memcpy(dst_row, src_row, static_cast<size_t>(width));
    } else {
      for (int x = 0; x < width; ++x) {
        dst_row[3 * x + 0] = src_row[3 * x + FI_RGBA_RED];
        dst_row[3 * x + 1] = src_row[3 * x + FI_RGBA_GREEN];
        dst_row[3 * x + 2] = src_row[3 * x + FI_RGBA_BLUE];
      }
    }
  }

  if (work_dib != raw_dib) {
    FreeImage_Unload(work_dib);
  }
  FreeImage_Unload(raw_dib);
  return true;
}

bool SavePng(const std::string& file_path, const uint8_t* data, int width,
             int height, int channels) {
  if (data == nullptr || width <= 0 || height <= 0 ||
      (channels != 1 && channels != 3)) {
    return false;
  }

  fs::create_directories(fs::path(file_path).parent_path());

  const int bpp = channels * 8;
  FIBITMAP* dib = FreeImage_Allocate(width, height, bpp);
  if (dib == nullptr) {
    return false;
  }

  if (channels == 1) {
    RGBQUAD* pal = FreeImage_GetPalette(dib);
    for (int i = 0; i < 256; ++i) {
      pal[i].rgbRed = static_cast<uint8_t>(i);
      pal[i].rgbGreen = static_cast<uint8_t>(i);
      pal[i].rgbBlue = static_cast<uint8_t>(i);
    }
  }

  for (int y = 0; y < height; ++y) {
    const uint8_t* src_row =
        data + static_cast<size_t>(y) * width * channels;
    uint8_t* dst_row = FreeImage_GetScanLine(dib, height - 1 - y);
    if (channels == 1) {
      std::memcpy(dst_row, src_row, static_cast<size_t>(width));
    } else {
      for (int x = 0; x < width; ++x) {
        dst_row[3 * x + FI_RGBA_RED] = src_row[3 * x + 0];
        dst_row[3 * x + FI_RGBA_GREEN] = src_row[3 * x + 1];
        dst_row[3 * x + FI_RGBA_BLUE] = src_row[3 * x + 2];
      }
    }
  }

  const BOOL ok = FreeImage_Save(FIF_PNG, dib, file_path.c_str(), 0);
  FreeImage_Unload(dib);
  return ok == TRUE;
}

bool SaveComparisonPng(const std::string& file_path,
                       const uint8_t* left_gray,
                       const uint8_t* mid_gray,
                       const uint8_t* right_gray,
                       int width, int height) {
  if (left_gray == nullptr || mid_gray == nullptr || right_gray == nullptr ||
      width <= 0 || height <= 0) {
    return false;
  }

  const int gap = 8;
  const int total_w = width * 3 + gap * 2;
  std::vector<uint8_t> canvas(static_cast<size_t>(total_w) * height, 32);

  for (int y = 0; y < height; ++y) {
    const size_t src_off = static_cast<size_t>(y) * width;
    uint8_t* dst_row = canvas.data() + static_cast<size_t>(y) * total_w;
    std::memcpy(dst_row, left_gray + src_off, width);
    std::memcpy(dst_row + width + gap, mid_gray + src_off, width);
    std::memcpy(dst_row + 2 * (width + gap), right_gray + src_off, width);
  }

  return SavePng(file_path, canvas.data(), total_w, height, 1);
}

}  // namespace cuda_batch
