#include "projector/image_video_loader.h"
#include "core/common.h"
#include <cmath>

#ifdef GAI_OPENMP
#include <omp.h>
#endif

#include <iostream>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <limits>
#include <cstdint>

#if defined(_WIN32) || defined(_MSC_VER)
#include <windows.h>
#else
#include <unistd.h>
#include <sys/wait.h>
#include <cerrno>
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wtype-limits"
#endif

#define STB_IMAGE_IMPLEMENTATION
#include "projector/stb_image.h"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace gai {

namespace {





static bool run_capture(const std::vector<std::string>& args, std::vector<uint8_t>& out) {
    if (args.empty()) return false;
#if defined(_WIN32) || defined(_MSC_VER)
    
    
    std::string cmdline;
    for (const auto& a : args) {
        cmdline += '"';
        for (char c : a) {
            if (c == '"' || c == '\\') cmdline += '\\';
            cmdline += c;
        }
        cmdline += "\" ";
    }
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return false;
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.hStdOutput = wr;
    si.hStdError  = GetStdHandle(STD_ERROR_HANDLE);
    si.dwFlags |= STARTF_USESTDHANDLES;
    PROCESS_INFORMATION pi{};
    std::wstring wcmd(cmdline.begin(), cmdline.end());
    const BOOL ok = CreateProcessW(nullptr, wcmd.data(), nullptr, nullptr, TRUE,
                                   0, nullptr, nullptr, &si, &pi);
    CloseHandle(wr);
    if (!ok) { CloseHandle(rd); return false; }
    uint8_t buf[65536];
    DWORD got = 0;
    while (ReadFile(rd, buf, sizeof(buf), &got, nullptr) && got > 0)
        out.insert(out.end(), buf, buf + got);
    CloseHandle(rd);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return code == 0;
#else
    int fds[2];
    if (pipe(fds) != 0) return false;
    const pid_t pid = fork();
    if (pid < 0) { close(fds[0]); close(fds[1]); return false; }
    if (pid == 0) {
        close(fds[0]);
        if (dup2(fds[1], STDOUT_FILENO) < 0) _exit(127);
        close(fds[1]);
        std::vector<char*> av;
        av.reserve(args.size() + 1);
        for (const auto& a : args) av.push_back(const_cast<char*>(a.c_str()));
        av.push_back(nullptr);
        execvp(args[0].c_str(), av.data());
        _exit(127);
    }
    close(fds[1]);
    uint8_t buf[65536];
    ssize_t got = 0;
    bool read_error = false;
    while ((got = read(fds[0], buf, sizeof(buf))) > 0)
        out.insert(out.end(), buf, buf + got);
    if (got < 0) read_error = true;
    close(fds[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    return !read_error && WIFEXITED(status) && WEXITSTATUS(status) == 0;
#endif
}

static double probe_video_duration_seconds(const std::string& path) {
    std::vector<uint8_t> captured;
    const bool ok = run_capture({"ffprobe", "-v", "error",
                                 "-show_entries", "format=duration",
                                 "-of", "default=noprint_wrappers=1:nokey=1",
                                 path},
                                captured);
    if (!ok || captured.empty()) return 0.0;

    const std::string value(captured.begin(), captured.end());
    char* end = nullptr;
    const double duration = std::strtod(value.c_str(), &end);
    if (end == value.c_str() || !std::isfinite(duration) || duration <= 0.0)
        return 0.0;
    return duration;
}

} 

bool load_ppm_raw(const std::string& path, float* out, int C, int H, int W) {
    if (!out || (C != 1 && C != 3) || H <= 0 || W <= 0) return false;

    const uint64_t pixels = static_cast<uint64_t>(W) * static_cast<uint64_t>(H);
    if (pixels == 0 || pixels > (512ull << 20) / (3ull * sizeof(float)))
        return false;

    std::ifstream f(path, std::ios::binary);
    if (!f.good()) return false;

    char magic[2]{};
    if (!f.read(magic, sizeof(magic))) return false;
    const bool color = magic[0] == 'P' && magic[1] == '6';
    const bool gray = magic[0] == 'P' && magic[1] == '5';
    if (!color && !gray) return false;

    auto skip_header_space = [&]() -> bool {
        while (true) {
            const int c = f.peek();
            if (c == EOF) return false;
            if (c == '#') {
                std::string comment;
                std::getline(f, comment);
                if (!f.good() && !f.eof()) return false;
                continue;
            }
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
                c == '\f' || c == '\v') {
                f.get();
                continue;
            }
            return true;
        }
    };

    auto read_header_int = [&](int& value) -> bool {
        if (!skip_header_space()) return false;
        uint64_t parsed = 0;
        bool have_digit = false;
        while (true) {
            const int c = f.peek();
            if (c < '0' || c > '9') break;
            have_digit = true;
            f.get();
            const uint64_t digit = static_cast<uint64_t>(c - '0');
            if (parsed > (static_cast<uint64_t>(std::numeric_limits<int>::max()) - digit) / 10)
                return false;
            parsed = parsed * 10 + digit;
        }
        if (!have_digit) return false;
        value = static_cast<int>(parsed);
        return true;
    };

    int width = 0, height = 0, max_value = 0;
    if (!read_header_int(width) || !read_header_int(height) ||
        !read_header_int(max_value))
        return false;
    if (width != W || height != H || max_value <= 0 || max_value > 65535)
        return false;

    // The binary raster starts after exactly one mandatory header delimiter.
    // Do not skip arbitrary whitespace here: 0x0A/0x20 can be valid pixel bytes.
    const int delimiter = f.get();
    if (delimiter == EOF ||
        !(delimiter == ' ' || delimiter == '\t' || delimiter == '\n' ||
          delimiter == '\r' || delimiter == '\f' || delimiter == '\v'))
        return false;
    if (delimiter == '\r' && f.peek() == '\n') f.get();

    const uint64_t source_channels = color ? 3ull : 1ull;
    const uint64_t sample_count = pixels * source_channels;
    const uint64_t bytes_per_sample = max_value < 256 ? 1ull : 2ull;
    if (sample_count > (512ull << 20) / bytes_per_sample) return false;
    const size_t raster_bytes = static_cast<size_t>(sample_count * bytes_per_sample);
    std::vector<uint8_t> raster(raster_bytes);
    if (!f.read(reinterpret_cast<char*>(raster.data()),
                static_cast<std::streamsize>(raster.size())))
        return false;

    auto sample_at = [&](uint64_t sample_index, uint32_t& value) -> bool {
        if (bytes_per_sample == 1) {
            value = raster[static_cast<size_t>(sample_index)];
        } else {
            const size_t offset = static_cast<size_t>(sample_index * 2ull);
            value = (static_cast<uint32_t>(raster[offset]) << 8) |
                    static_cast<uint32_t>(raster[offset + 1]);
        }
        return value <= static_cast<uint32_t>(max_value);
    };

    const float inv_max = 1.0f / static_cast<float>(max_value);
    if (color) {
        for (uint64_t p = 0; p < pixels; ++p) {
            uint32_t r = 0, g = 0, b = 0;
            if (!sample_at(p * 3ull, r) ||
                !sample_at(p * 3ull + 1ull, g) ||
                !sample_at(p * 3ull + 2ull, b))
                return false;
            if (C == 3) {
                out[p] = static_cast<float>(r) * inv_max;
                out[pixels + p] = static_cast<float>(g) * inv_max;
                out[2ull * pixels + p] = static_cast<float>(b) * inv_max;
            } else {
                const float luminance = 0.299f * static_cast<float>(r) +
                                        0.587f * static_cast<float>(g) +
                                        0.114f * static_cast<float>(b);
                out[p] = luminance * inv_max;
            }
        }
    } else {
        for (uint64_t p = 0; p < pixels; ++p) {
            uint32_t gray_value = 0;
            if (!sample_at(p, gray_value)) return false;
            const float value = static_cast<float>(gray_value) * inv_max;
            for (int channel = 0; channel < C; ++channel)
                out[static_cast<uint64_t>(channel) * pixels + p] = value;
        }
    }
    return true;
}

bool resize_bilinear_rgb(const uint8_t* src, int src_w, int src_h,
                         float* dst_chw, int dst_w, int dst_h,
                         bool keep_aspect_ratio) {
    if (!src || !dst_chw || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0)
        return false;

    constexpr uint64_t kMaxImageBytes = 512ull << 20;
    const uint64_t src_pixels = static_cast<uint64_t>(src_w) *
                                static_cast<uint64_t>(src_h);
    const uint64_t dst_pixels = static_cast<uint64_t>(dst_w) *
                                static_cast<uint64_t>(dst_h);
    if (src_pixels == 0 || dst_pixels == 0 ||
        src_pixels > kMaxImageBytes / 3ull ||
        dst_pixels > kMaxImageBytes / (3ull * sizeof(float)))
        return false;

    const float inv255 = 1.0f / 255.0f;
    const size_t plane_stride = static_cast<size_t>(dst_pixels);
    float* r_plane = dst_chw;
    float* g_plane = r_plane + plane_stride;
    float* b_plane = g_plane + plane_stride;

    if (src_w == dst_w && src_h == dst_h) {
#ifdef GAI_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (size_t i = 0; i < plane_stride; ++i) {
            const size_t src_idx = static_cast<size_t>(i) * 3;
            r_plane[i] = static_cast<float>(src[src_idx + 0]) * inv255;
            g_plane[i] = static_cast<float>(src[src_idx + 1]) * inv255;
            b_plane[i] = static_cast<float>(src[src_idx + 2]) * inv255;
        }
        return true;
    }

    if (keep_aspect_ratio) {
        const float scale = std::min(static_cast<float>(dst_w) / static_cast<float>(src_w),
                                     static_cast<float>(dst_h) / static_cast<float>(src_h));
        const int scaled_w = std::max(1, std::min(dst_w, static_cast<int>(std::round(src_w * scale))));
        const int scaled_h = std::max(1, std::min(dst_h, static_cast<int>(std::round(src_h * scale))));
        const int offset_x = (dst_w - scaled_w) / 2;
        const int offset_y = (dst_h - scaled_h) / 2;

        const float bg_color = 0.5f;
#ifdef GAI_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (size_t i = 0; i < plane_stride; ++i) {
            r_plane[i] = bg_color;
            g_plane[i] = bg_color;
            b_plane[i] = bg_color;
        }

        const float src_to_scaled_x = static_cast<float>(src_w) / static_cast<float>(scaled_w);
        const float src_to_scaled_y = static_cast<float>(src_h) / static_cast<float>(scaled_h);

#ifdef GAI_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int sy = 0; sy < scaled_h; ++sy) {
            const int dst_y = offset_y + sy;
            const float src_yf = (static_cast<float>(sy) + 0.5f) * src_to_scaled_y - 0.5f;
            const int y0 = std::clamp(static_cast<int>(std::floor(src_yf)), 0, src_h - 1);
            const int y1 = std::clamp(y0 + 1, 0, src_h - 1);
            const float wy1 = std::clamp(src_yf - static_cast<float>(y0), 0.0f, 1.0f);
            const float wy0 = 1.0f - wy1;

            const size_t row_dst_offset = static_cast<size_t>(dst_y) * dst_w;
            const size_t row_src0_offset = static_cast<size_t>(y0) * src_w * 3;
            const size_t row_src1_offset = static_cast<size_t>(y1) * src_w * 3;

            for (int sx = 0; sx < scaled_w; ++sx) {
                const int dst_x = offset_x + sx;
                const float src_xf = (static_cast<float>(sx) + 0.5f) * src_to_scaled_x - 0.5f;
                const int x0 = std::clamp(static_cast<int>(std::floor(src_xf)), 0, src_w - 1);
                const int x1 = std::clamp(x0 + 1, 0, src_w - 1);
                const float wx1 = std::clamp(src_xf - static_cast<float>(x0), 0.0f, 1.0f);
                const float wx0 = 1.0f - wx1;

                const float w00 = wx0 * wy0;
                const float w10 = wx1 * wy0;
                const float w01 = wx0 * wy1;
                const float w11 = wx1 * wy1;

                const uint8_t* p00 = src + row_src0_offset + static_cast<size_t>(x0) * 3;
                const uint8_t* p10 = src + row_src0_offset + static_cast<size_t>(x1) * 3;
                const uint8_t* p01 = src + row_src1_offset + static_cast<size_t>(x0) * 3;
                const uint8_t* p11 = src + row_src1_offset + static_cast<size_t>(x1) * 3;

                const size_t d_idx = row_dst_offset + dst_x;
                r_plane[d_idx] = (w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0]) * inv255;
                g_plane[d_idx] = (w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1]) * inv255;
                b_plane[d_idx] = (w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2]) * inv255;
            }
        }
        return true;
    }

    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);

#ifdef GAI_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int dst_y = 0; dst_y < dst_h; ++dst_y) {
        const float src_yf = (static_cast<float>(dst_y) + 0.5f) * scale_y - 0.5f;
        const int y0 = std::clamp(static_cast<int>(std::floor(src_yf)), 0, src_h - 1);
        const int y1 = std::clamp(y0 + 1, 0, src_h - 1);
        const float wy1 = std::clamp(src_yf - static_cast<float>(y0), 0.0f, 1.0f);
        const float wy0 = 1.0f - wy1;

        const size_t row_dst_offset = static_cast<size_t>(dst_y) * dst_w;
        const size_t row_src0_offset = static_cast<size_t>(y0) * src_w * 3;
        const size_t row_src1_offset = static_cast<size_t>(y1) * src_w * 3;

        for (int dst_x = 0; dst_x < dst_w; ++dst_x) {
            const float src_xf = (static_cast<float>(dst_x) + 0.5f) * scale_x - 0.5f;
            const int x0 = std::clamp(static_cast<int>(std::floor(src_xf)), 0, src_w - 1);
            const int x1 = std::clamp(x0 + 1, 0, src_w - 1);
            const float wx1 = std::clamp(src_xf - static_cast<float>(x0), 0.0f, 1.0f);
            const float wx0 = 1.0f - wx1;

            const float w00 = wx0 * wy0;
            const float w10 = wx1 * wy0;
            const float w01 = wx0 * wy1;
            const float w11 = wx1 * wy1;

            const uint8_t* p00 = src + row_src0_offset + static_cast<size_t>(x0) * 3;
            const uint8_t* p10 = src + row_src0_offset + static_cast<size_t>(x1) * 3;
            const uint8_t* p01 = src + row_src1_offset + static_cast<size_t>(x0) * 3;
            const uint8_t* p11 = src + row_src1_offset + static_cast<size_t>(x1) * 3;

            const size_t d_idx = row_dst_offset + dst_x;
            r_plane[d_idx] = (w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0]) * inv255;
            g_plane[d_idx] = (w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1]) * inv255;
            b_plane[d_idx] = (w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2]) * inv255;
        }
    }
    return true;
}

ImageBuffer load_image_from_memory(const uint8_t* data, size_t len, int target_w, int target_h,
                                   bool keep_aspect_ratio) {
    ImageBuffer buf;
    buf.width = target_w;
    buf.height = target_h;
    buf.channels = 3;
    if (!data || len == 0 || len > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        target_w <= 0 || target_h <= 0)
        return buf;
    const uint64_t pixels = static_cast<uint64_t>(target_w) * static_cast<uint64_t>(target_h);
    if (pixels == 0 || pixels > (512ull << 20) / (3ull * sizeof(float))) return buf;

    int w = 0, h = 0, comp = 0;
    stbi_uc* raw_rgb = stbi_load_from_memory(data, static_cast<int>(len), &w, &h, &comp, 3);
    if (!raw_rgb) {
        return buf;
    }

    buf.chw_data.assign(static_cast<size_t>(pixels) * 3ull, 0.0f);
    const bool resized = resize_bilinear_rgb(raw_rgb, w, h, buf.chw_data.data(),
                                              target_w, target_h, keep_aspect_ratio);
    stbi_image_free(raw_rgb);
    if (!resized) {
        buf.chw_data.clear();
        return buf;
    }
    buf.valid = true;
    return buf;
}

ImageBuffer load_image_any(const std::string& path, int target_w, int target_h,
                           bool keep_aspect_ratio) {
    ImageBuffer buf;
    buf.width = target_w;
    buf.height = target_h;
    buf.channels = 3;
    if (target_w <= 0 || target_h <= 0) return buf;
    const uint64_t pixels = static_cast<uint64_t>(target_w) * static_cast<uint64_t>(target_h);
    if (pixels == 0 || pixels > (512ull << 20) / (3ull * sizeof(float))) return buf;
    buf.chw_data.assign(static_cast<size_t>(pixels) * 3ull, 0.0f);

    int w = 0, h = 0, comp = 0;
    stbi_uc* raw_rgb = stbi_load(path.c_str(), &w, &h, &comp, 3);
    if (raw_rgb) {
        const bool resized = resize_bilinear_rgb(raw_rgb, w, h, buf.chw_data.data(),
                                                  target_w, target_h, keep_aspect_ratio);
        stbi_image_free(raw_rgb);
        if (resized) {
            buf.valid = true;
            return buf;
        }
        buf.chw_data.clear();
        return buf;
    }

    if (path.size() >= 4 &&
        (path.substr(path.size() - 4) == ".ppm" ||
         path.substr(path.size() - 4) == ".pgm" ||
         path.substr(path.size() - 4) == ".pnm")) {
        if (load_ppm_raw(path, buf.chw_data.data(), 3, target_h, target_w)) {
            buf.valid = true;
            return buf;
        }
    }

    const std::string scale = strfmt("scale=%d:%d", target_w, target_h);
    std::vector<uint8_t> ffmpeg_rgb;
    const bool ffmpeg_ok = run_capture({"ffmpeg", "-v", "error", "-i", path,
                                        "-vf", scale, "-frames:v", "1",
                                        "-f", "rawvideo",
                                        "-pix_fmt", "rgb24", "-"}, ffmpeg_rgb);

    const size_t raw_bytes = static_cast<size_t>(pixels) * 3ull;
    if (!ffmpeg_ok || ffmpeg_rgb.size() < raw_bytes) {
        log_warn(strfmt("[vision] ffmpeg could not decode %s (%zu of %zu bytes)",
                        path.c_str(), ffmpeg_rgb.size(), raw_bytes));
        return buf;
    }

    const float inv255 = 1.0f / 255.0f;
    const size_t plane_stride = static_cast<size_t>(target_w) * target_h;
    float* r_plane = buf.chw_data.data();
    float* g_plane = r_plane + plane_stride;
    float* b_plane = g_plane + plane_stride;

#ifdef GAI_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < target_w * target_h; ++i) {
        const size_t src_idx = static_cast<size_t>(i) * 3;
        r_plane[i] = static_cast<float>(ffmpeg_rgb[src_idx + 0]) * inv255;
        g_plane[i] = static_cast<float>(ffmpeg_rgb[src_idx + 1]) * inv255;
        b_plane[i] = static_cast<float>(ffmpeg_rgb[src_idx + 2]) * inv255;
    }

    buf.valid = true;
    return buf;
}

VideoBuffer load_video_any(const std::string& path, int max_frames, int target_w, int target_h,
                           bool keep_aspect_ratio) {
    VideoBuffer vbuf;
    vbuf.width = target_w;
    vbuf.height = target_h;
    vbuf.channels = 3;

    if (max_frames <= 0 || max_frames > 4096 ||
        target_w <= 0 || target_h <= 0)
        return vbuf;
    const uint64_t frame_pixels = static_cast<uint64_t>(target_w) *
                                  static_cast<uint64_t>(target_h);
    constexpr uint64_t kMaxVideoBytes = 512ull << 20;
    if (frame_pixels == 0 ||
        frame_pixels > kMaxVideoBytes / (3ull * sizeof(float)) ||
        static_cast<uint64_t>(max_frames) >
            kMaxVideoBytes / (frame_pixels * 3ull * sizeof(float)))
        return vbuf;

    const double duration = probe_video_duration_seconds(path);
    std::vector<std::string> args{"ffmpeg", "-v", "error"};
    std::string vf_filter;

    if (max_frames == 1 && duration > 0.0) {
        // A single-frame request should sample the middle, not the first frame.
        args.push_back("-ss");
        args.push_back(strfmt("%.6f", duration * 0.5));
        vf_filter = keep_aspect_ratio
            ? strfmt("scale=%d:%d:force_original_aspect_ratio=decrease,pad=%d:%d:(ow-iw)/2:(oh-ih)/2:color=gray",
                     target_w, target_h, target_w, target_h)
            : strfmt("scale=%d:%d", target_w, target_h);
    } else {
        // Decode at a duration-aware rate and hard-cap output frames in ffmpeg.
        // If ffprobe is unavailable, preserve a bounded 2 FPS fallback.
        const double fps = duration > 0.0
            ? std::clamp(static_cast<double>(max_frames) / duration, 0.001, 240.0)
            : 2.0;
        vf_filter = keep_aspect_ratio
            ? strfmt("fps=%.10g,scale=%d:%d:force_original_aspect_ratio=decrease,pad=%d:%d:(ow-iw)/2:(oh-ih)/2:color=gray",
                     fps, target_w, target_h, target_w, target_h)
            : strfmt("fps=%.10g,scale=%d:%d", fps, target_w, target_h);
    }

    args.insert(args.end(), {"-i", path, "-vf", vf_filter,
                             "-frames:v", std::to_string(max_frames),
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"});

    std::vector<uint8_t> raw_all;
    const bool ffmpeg_ok = run_capture(args, raw_all);
    const size_t frame_pixels_size = static_cast<size_t>(frame_pixels);
    const size_t frame_bytes = frame_pixels_size * 3ull;
    const float inv255 = 1.0f / 255.0f;

    if (!ffmpeg_ok || frame_bytes == 0 || raw_all.size() < frame_bytes) {
        log_warn("[vision] no video frames could be extracted from: " + path);
        return vbuf;
    }

    const size_t plane_stride = frame_pixels_size;
    const uint8_t* cursor = raw_all.data();
    size_t remaining = raw_all.size();
    vbuf.frames.reserve(static_cast<size_t>(max_frames));

    while (remaining >= frame_bytes &&
           static_cast<int>(vbuf.frames.size()) < max_frames) {
        std::vector<float> chw(frame_pixels_size * 3ull);
        float* r_plane = chw.data();
        float* g_plane = r_plane + plane_stride;
        float* b_plane = g_plane + plane_stride;

#ifdef GAI_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (i64 i = 0; i < static_cast<i64>(frame_pixels_size); ++i) {
            const size_t src_idx = static_cast<size_t>(i) * 3;
            r_plane[i] = static_cast<float>(cursor[src_idx + 0]) * inv255;
            g_plane[i] = static_cast<float>(cursor[src_idx + 1]) * inv255;
            b_plane[i] = static_cast<float>(cursor[src_idx + 2]) * inv255;
        }
        vbuf.frames.push_back(std::move(chw));
        cursor += frame_bytes;
        remaining -= frame_bytes;
    }

    // Drop the bounded RGB staging buffer as soon as frames are converted to CHW.
    std::vector<uint8_t>().swap(raw_all);

    if (vbuf.frames.empty()) {
        log_warn("[vision] no video frames could be extracted from: " + path);
        return vbuf;
    }

    vbuf.num_frames = static_cast<int>(vbuf.frames.size());
    vbuf.valid = true;
    return vbuf;
}

}
