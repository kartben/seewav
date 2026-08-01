/*
 * seewav - Audio waveform visualization generator (OPTIMIZED VERSION)
 *
 * This is free and unencumbered software released into the public domain.
 * Original Python implementation: adefossez
 * C++ port for improved performance.
 *
 * OPTIMIZATIONS:
 * - Raw frame data piped directly to FFmpeg (no PNG encoding/disk I/O)
 * - Rendering and encoding run concurrently: a persistent worker pool feeds an
 *   ordered sink that a dedicated writer thread drains into FFmpeg's stdin
 * - Zero-copy frames: workers draw into a recycled pool of Cairo surfaces and
 *   the writer pipes those surfaces out directly, so no frame is ever
 *   allocated, cleared or copied
 * - Opaque RGB24 surfaces piped as bgr0, skipping alpha bookkeeping in both
 *   Cairo and swscale
 * - Parallel envelope extraction, binary-searched speaker lookup
 * - Native PNG loading for background images
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include <cairo.h>

// Simple JSON parser (minimal, supports our use case)
namespace json {

struct Value;
using Object = std::map<std::string, Value>;
using Array = std::vector<Value>;

struct Value {
    enum Type { Null, Bool, Number, String, ArrayType, ObjectType };
    Type type = Null;
    bool bval = false;
    double nval = 0;
    std::string sval;
    Array arr;
    Object obj;

    Value() = default;
    Value(bool b) : type(Bool), bval(b) {}
    Value(double n) : type(Number), nval(n) {}
    Value(const std::string& s) : type(String), sval(s) {}
    Value(const char* s) : type(String), sval(s) {}
    Value(Array a) : type(ArrayType), arr(std::move(a)) {}
    Value(Object o) : type(ObjectType), obj(std::move(o)) {}

    const Value& operator[](const std::string& key) const {
        static Value null_val;
        if (type != ObjectType) return null_val;
        auto it = obj.find(key);
        return it != obj.end() ? it->second : null_val;
    }

    const Value& operator[](size_t idx) const {
        static Value null_val;
        if (type != ArrayType || idx >= arr.size()) return null_val;
        return arr[idx];
    }

    std::string as_string() const { return type == String ? sval : ""; }
    double as_double() const { return type == Number ? nval : 0; }
    int as_int() const { return type == Number ? static_cast<int>(nval) : 0; }
    bool is_null() const { return type == Null; }
};

class Parser {
    const std::string& s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    }

    char peek() { skip_ws(); return pos < s.size() ? s[pos] : '\0'; }
    char get() { skip_ws(); return pos < s.size() ? s[pos++] : '\0'; }

    Value parse_string() {
        std::string result;
        ++pos;
        while (pos < s.size() && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < s.size()) {
                ++pos;
                switch (s[pos]) {
                    case 'n': result += '\n'; break;
                    case 't': result += '\t'; break;
                    case 'r': result += '\r'; break;
                    case '\\': result += '\\'; break;
                    case '"': result += '"'; break;
                    case '/': result += '/'; break;
                    case 'u': if (pos + 4 < s.size()) pos += 4; break;
                    default: result += s[pos]; break;
                }
            } else {
                result += s[pos];
            }
            ++pos;
        }
        if (pos < s.size()) ++pos;
        return Value(result);
    }

    Value parse_number() {
        size_t start = pos;
        if (s[pos] == '-') ++pos;
        while (pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[pos])) || s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E' || s[pos] == '+' || s[pos] == '-')) {
            if ((s[pos] == 'e' || s[pos] == 'E') && pos > start) ++pos;
            else if (s[pos] == '+' || s[pos] == '-') {
                if (pos > start && (s[pos-1] == 'e' || s[pos-1] == 'E')) ++pos;
                else break;
            } else ++pos;
        }
        return Value(std::stod(s.substr(start, pos - start)));
    }

    Value parse_value() {
        char c = peek();
        if (c == '"') return parse_string();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == 't') { pos += 4; return Value(true); }
        if (c == 'f') { pos += 5; return Value(false); }
        if (c == 'n') { pos += 4; return Value(); }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
        return Value();
    }

    Value parse_array() {
        Array arr;
        get();
        while (peek() != ']' && peek() != '\0') {
            arr.push_back(parse_value());
            if (peek() == ',') get();
        }
        get();
        return Value(std::move(arr));
    }

    Value parse_object() {
        Object obj;
        get();
        while (peek() != '}' && peek() != '\0') {
            if (peek() != '"') break;
            auto key = parse_string().sval;
            if (get() != ':') break;
            obj[key] = parse_value();
            if (peek() == ',') get();
        }
        get();
        return Value(std::move(obj));
    }

public:
    Parser(const std::string& input) : s(input) {}
    Value parse() { return parse_value(); }
};

Value parse(const std::string& s) { return Parser(s).parse(); }

} // namespace json

// Color struct
struct Color {
    double r = 0, g = 0, b = 0, a = 1.0;
    Color() = default;
    Color(double r_, double g_, double b_, double a_ = 1.0) : r(r_), g(g_), b(b_), a(a_) {}
};

// Circular layout params
struct CircularParams {
    double cx = 0.5, cy = 0.5, radius = 0.33, amp_span = 0.05;
};

// Speaker segment
struct SpeakerSegment {
    double start, end;
    std::string speaker;
};

// A reusable rendering slot: one Cairo surface plus the scratch buffers a
// frame needs. Slots are created once and recycled between the render workers
// and the writer thread, so the per-frame cost of allocating, zeroing and
// copying a full frame buffer disappears entirely.
struct RenderSlot {
    cairo_surface_t* surface = nullptr;
    cairo_t* ctx = nullptr;
    unsigned char* pixels = nullptr;  // owned by `surface`, BGRX (bgr0)
    int stride = 0;
    int width = 0, height = 0;
    int index = -1;  // frame currently held by this slot

    // Per-frame scratch, sized once and then reused.
    std::vector<std::vector<float>> denvs;
    std::vector<Color> fg_colors;

    void init(int w, int h) {
        width = w;
        height = h;
        surface = cairo_image_surface_create(CAIRO_FORMAT_RGB24, w, h);
        ctx = cairo_create(surface);
        pixels = cairo_image_surface_get_data(surface);
        stride = cairo_image_surface_get_stride(surface);
    }

    // Cairo state is sticky across frames now that the context is reused, so
    // every frame starts by winding it back to the base transform.
    void begin_frame() {
        cairo_reset_clip(ctx);
        cairo_new_path(ctx);
        cairo_identity_matrix(ctx);
        cairo_scale(ctx, width, height);
    }

    ~RenderSlot() {
        if (ctx) cairo_destroy(ctx);
        if (surface) cairo_surface_destroy(surface);
    }
};

// Global state for rendering
struct RenderState {
    std::vector<std::vector<float>> envs;
    int rate;
    int bars;
    double speed;
    std::vector<float> smooth;
    std::vector<Color> fg_colors;
    Color bg_color;
    int width, height;
    double pos_factor;
    cairo_surface_t* bg_surface = nullptr;
    bool bg_needs_clear = false;  // only true for a background image with alpha
    std::optional<std::array<double, 4>> rect_norm;
    std::pair<double, double> bar_len_ratios;
    int total_frames;
    int fade_in_frames;
    int fade_out_frames;
    bool fade_elastic = false;
    std::vector<SpeakerSegment> speaker_segments;
    std::vector<double> speaker_segment_starts;  // parallel to speaker_segments
    std::map<std::string, Color> speaker_color_map;
    std::map<std::string, CircularParams> speaker_layout_map;
    double seek_seconds;
    bool circular;
    std::optional<CircularParams> default_circular_params;
};

// Terminal color helpers
std::string colorize(const std::string& text, int color) {
    if (!isatty(fileno(stderr))) return text;
    return "\033[" + std::to_string(color) + "m" + text + "\033[0m";
}

void fatal(const std::string& msg) {
    std::cerr << colorize("error: ", 1) << msg << std::endl;
    std::exit(1);
}

// Execute command and capture output
std::string exec_command(const std::vector<std::string>& args, bool capture_stdout = true, const std::string& cwd = "") {
    std::string cmd;
    for (const auto& arg : args) {
        if (!cmd.empty()) cmd += " ";
        if (arg.find(' ') != std::string::npos || arg.find('(') != std::string::npos) {
            cmd += "'" + arg + "'";
        } else {
            cmd += arg;
        }
    }
    if (!cwd.empty()) {
        cmd = "cd '" + cwd + "' && " + cmd;
    }
    if (!capture_stdout) {
        int ret = std::system(cmd.c_str());
        if (ret != 0) throw std::runtime_error("Command failed: " + cmd);
        return "";
    }

    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) throw std::runtime_error("popen() failed for: " + cmd);

    std::string result;
    char buffer[4096];
    while (fgets(buffer, sizeof(buffer), pipe)) {
        result += buffer;
    }

    int status = pclose(pipe);
    if (status != 0) {
        throw std::runtime_error("Command failed: " + cmd);
    }
    return result;
}

// Read media info using ffprobe
json::Value read_info(const std::string& media) {
    std::string output = exec_command({
        "ffprobe", "-loglevel", "panic", media,
        "-print_format", "json", "-show_format", "-show_streams"
    });
    return json::parse(output);
}

// Read audio using ffmpeg
std::pair<std::vector<float>, double> read_audio(const std::string& audio,
    std::optional<double> seek, std::optional<double> duration, int& channels) {

    auto info = read_info(audio);
    const auto& stream = info["streams"][0];
    if (stream["codec_type"].as_string() != "audio") {
        throw std::runtime_error(audio + " should contain only audio.");
    }
    channels = stream["channels"].as_int();
    double samplerate = std::stod(stream["sample_rate"].as_string());

    std::vector<std::string> cmd = {"ffmpeg", "-y", "-loglevel", "panic"};
    if (seek) {
        cmd.push_back("-ss");
        cmd.push_back(std::to_string(*seek));
    }
    cmd.push_back("-i");
    cmd.push_back(audio);
    if (duration) {
        cmd.push_back("-t");
        cmd.push_back(std::to_string(*duration));
    }
    cmd.push_back("-f");
    cmd.push_back("f32le");
    cmd.push_back("-");

    std::string cmdstr;
    for (const auto& arg : cmd) {
        if (!cmdstr.empty()) cmdstr += " ";
        if (arg.find(' ') != std::string::npos) {
            cmdstr += "'" + arg + "'";
        } else {
            cmdstr += arg;
        }
    }

    FILE* pipe = popen(cmdstr.c_str(), "r");
    if (!pipe) throw std::runtime_error("Failed to run ffmpeg");

    std::vector<float> samples;
    float buffer[4096];
    size_t n;
    while ((n = fread(buffer, sizeof(float), 4096, pipe)) > 0) {
        samples.insert(samples.end(), buffer, buffer + n);
    }
    pclose(pipe);

    return {samples, samplerate};
}

// Sigmoid function
inline double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

// Split [0, count) into contiguous chunks and run them on `jobs` threads.
template <typename Fn>
void parallel_for(int count, int jobs, Fn&& body) {
    if (count <= 0) return;
    jobs = std::clamp(jobs, 1, count);
    if (jobs == 1) {
        body(0, count);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(jobs);
    int per = (count + jobs - 1) / jobs;
    for (int lo = 0; lo < count; lo += per) {
        int hi = std::min(lo + per, count);
        threads.emplace_back([&body, lo, hi]() { body(lo, hi); });
    }
    for (auto& t : threads) t.join();
}

// Extract envelope
std::vector<float> envelope(const std::vector<float>& wav, int window, int stride, int jobs) {
    std::vector<float> padded(window / 2, 0.0f);
    padded.insert(padded.end(), wav.begin(), wav.end());
    padded.resize(padded.size() + window / 2, 0.0f);

    // Clamp in place; the separate `positive` copy was a whole extra pass over
    // the audio for no reason.
    for (auto& v : padded) v = std::max(0.0f, v);

    if (padded.size() < static_cast<size_t>(window) || stride <= 0) return {};
    int total_steps = static_cast<int>((padded.size() - window) / stride);
    std::vector<float> result(std::max(0, total_steps));

    // Every window sum is independent of the others, so this splits across
    // threads without touching the arithmetic — bit-identical to the old loop.
    parallel_for(total_steps, jobs, [&](int lo, int hi) {
        for (int step = lo; step < hi; ++step) {
            const float* p = padded.data() + static_cast<size_t>(step) * stride;
            float sum = 0.0f;
            for (int j = 0; j < window; ++j) {
                sum += p[j];
            }
            float avg = sum / static_cast<float>(window);
            result[step] = 1.9f * (static_cast<float>(sigmoid(2.5 * avg)) - 0.5f);
        }
    });

    return result;
}

// Interpolation
inline double interpole(double x1, double y1, double x2, double y2, double x) {
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1);
}

// Create hanning window
std::vector<float> hanning(int size) {
    std::vector<float> window(size);
    for (int i = 0; i < size; ++i) {
        window[i] = 0.5f * (1.0f - std::cos(2.0f * M_PI * i / (size - 1)));
    }
    return window;
}

// OPTIMIZED: Draw straight into a recycled slot surface (no PNG encoding, and
// no per-frame allocation either).
void draw_env_into(
    RenderSlot& slot,
    const std::vector<std::vector<float>>& envs,
    const std::vector<Color>& fg_colors,
    const Color& bg_color,
    int width, int height,
    cairo_surface_t* bg_surface,
    bool bg_needs_clear,
    const std::optional<std::array<double, 4>>& rect_norm,
    std::pair<double, double> bar_len_ratios,
    double fade_alpha,
    bool circular,
    const std::optional<CircularParams>& circular_params
) {
    slot.begin_frame();
    cairo_t* ctx = slot.ctx;

    if (bg_surface) {
        cairo_save(ctx);
        cairo_identity_matrix(ctx);
        if (bg_needs_clear) {
            // A see-through background used to land on a transparent ARGB32
            // surface and reach FFmpeg premultiplied, i.e. blended toward
            // black. Clearing first reproduces that on an opaque surface. Fully
            // opaque images skip this and stay single-pass.
            cairo_set_source_rgb(ctx, 0, 0, 0);
            cairo_paint(ctx);
        }
        cairo_set_source_surface(ctx, bg_surface, 0, 0);
        cairo_paint(ctx);
        cairo_restore(ctx);
    } else {
        cairo_set_source_rgb(ctx, bg_color.r, bg_color.g, bg_color.b);
        cairo_rectangle(ctx, 0, 0, 1, 1);
        cairo_fill(ctx);
    }

    double rx = 0, ry = 0, rw = 1, rh = 1;
    if (rect_norm) {
        rx = (*rect_norm)[0];
        ry = (*rect_norm)[1];
        rw = (*rect_norm)[2];
        rh = (*rect_norm)[3];
        cairo_save(ctx);
        cairo_rectangle(ctx, rx, ry, rw, rh);
        cairo_clip(ctx);
        cairo_translate(ctx, rx, ry);
        cairo_scale(ctx, rw, rh);
    }

    int K = static_cast<int>(envs.size());
    int T = K > 0 ? static_cast<int>(envs[0].size()) : 0;
    double pad_ratio = 0.1;
    double bar_width = 1.0 / (T * (1 + 2 * pad_ratio));
    double pad = pad_ratio * bar_width;
    double delta = 2 * pad + bar_width;

    double top_ratio = bar_len_ratios.first;
    double bottom_ratio = bar_len_ratios.second;

    if (!circular) {
        cairo_set_line_width(ctx, bar_width);
        for (int step = 0; step < T; ++step) {
            for (int i = 0; i < K; ++i) {
                double half = 0.5 * envs[i][step];
                half /= K;
                double midrule = (1.0 + 2.0 * i) / (2.0 * K);
                const Color& col = fg_colors[std::min(i, static_cast<int>(fg_colors.size()) - 1)];

                cairo_set_source_rgba(ctx, col.r, col.g, col.b, col.a);
                cairo_move_to(ctx, pad + step * delta, midrule);
                cairo_line_to(ctx, pad + step * delta, midrule - top_ratio * half);
                cairo_stroke(ctx);

                cairo_set_source_rgba(ctx, col.r, col.g, col.b, 0.6 * col.a);
                cairo_move_to(ctx, pad + step * delta, midrule);
                cairo_line_to(ctx, pad + step * delta, midrule + bottom_ratio * half);
                cairo_stroke(ctx);
            }
        }
    } else {
        double cx = 0.5, cy = 0.5, base_radius = 0.33, amp_span = 0.05;
        if (circular_params) {
            cx = circular_params->cx;
            cy = circular_params->cy;
            base_radius = circular_params->radius;
            amp_span = circular_params->amp_span;
        }
        double ring_thickness = amp_span / std::max(1, K);

        double scale_x_px = static_cast<double>(width) * (rect_norm ? (*rect_norm)[2] : 1.0);
        double scale_y_px = static_cast<double>(height) * (rect_norm ? (*rect_norm)[3] : 1.0);
        double aspect_comp = scale_x_px / std::max(1e-12, scale_y_px);

        cairo_save(ctx);
        cairo_scale(ctx, 1.0, aspect_comp);
        cairo_set_line_width(ctx, bar_width);

        for (int step = 0; step < T; ++step) {
            double theta = -0.5 * M_PI + (2.0 * M_PI) * (step / static_cast<double>(T));
            double ct = std::cos(theta);
            double st = std::sin(theta);

            for (int i = 0; i < K; ++i) {
                double half = 0.5 * envs[i][step];
                half /= K;
                double base_r_i = base_radius + (i - 0.5 * (K - 1)) * ring_thickness;
                const Color& col = fg_colors[std::min(i, static_cast<int>(fg_colors.size()) - 1)];

                double out_len = top_ratio * half * amp_span;
                double r0 = base_r_i;
                double r1 = base_r_i + out_len;
                cairo_set_source_rgba(ctx, col.r, col.g, col.b, col.a);
                cairo_move_to(ctx, cx + r0 * ct, cy + r0 * st);
                cairo_line_to(ctx, cx + r1 * ct, cy + r1 * st);
                cairo_stroke(ctx);

                double in_len = bottom_ratio * half * amp_span;
                double r1b = base_r_i - in_len;
                cairo_set_source_rgba(ctx, col.r, col.g, col.b, 0.6 * col.a);
                cairo_move_to(ctx, cx + r0 * ct, cy + r0 * st);
                cairo_line_to(ctx, cx + r1b * ct, cy + r1b * st);
                cairo_stroke(ctx);
            }
        }
        cairo_restore(ctx);
    }

    if (rect_norm) {
        cairo_restore(ctx);
    }

    if (fade_alpha > 0.0) {
        cairo_set_source_rgba(ctx, 0.0, 0.0, 0.0, fade_alpha);
        cairo_rectangle(ctx, 0, 0, 1, 1);
        cairo_fill(ctx);
    }

    // The writer thread pipes slot.pixels out as-is: no copy, no PNG, nothing.
    cairo_surface_flush(slot.surface);
}

// Easing functions
double ease_linear(double x) { return x; }

double ease_elastic_in(double x) {
    if (x == 0) return 0.0;
    if (x == 1) return 1.0;
    double c = (2 * M_PI) / 3.0;
    return 1 - std::pow(2, 10 * (x - 1)) * std::cos((x * 10 - 10.75) * c);
}

// Render a single frame into a recycled slot
void render_frame_into(int idx, const RenderState& state, RenderSlot& slot) {
    double pos = idx * state.pos_factor;
    int off = static_cast<int>(pos);
    double loc = pos - off;

    // Reuse the slot's scratch vectors rather than allocating per frame.
    auto& denvs = slot.denvs;
    denvs.resize(state.envs.size());

    for (size_t c = 0; c < state.envs.size(); ++c) {
        const auto& env = state.envs[c];
        const int n = static_cast<int>(env.size());
        int start1 = off * state.bars;
        int start2 = (off + 1) * state.bars;

        // env is zero-padded, so out-of-range reads are just zeros.
        auto at = [&](int i) { return (i >= 0 && i < n) ? env[i] : 0.0f; };

        float maxval = 0.0f;
        for (int i = 0; i < state.bars; ++i) maxval = std::max(maxval, at(start2 + i));
        double maxvol = std::log10(1e-4 + maxval) * 10;
        double speedup = std::clamp(interpole(-6, 0.5, 0, 2, maxvol), 0.5, 2.0);
        double w = sigmoid(state.speed * speedup * (loc - 0.5));

        auto& denv = denvs[c];
        denv.resize(state.bars);
        for (int i = 0; i < state.bars; ++i) {
            denv[i] = static_cast<float>((1 - w) * at(start1 + i) + w * at(start2 + i));
            denv[i] *= state.smooth[i];
        }
    }

    // Compute fade alpha
    double fade_alpha = 0.0;
    auto ease = [&](double x) {
        if (state.fade_elastic) return ease_elastic_in(x);
        return ease_linear(x);
    };

    int fi = state.fade_in_frames;
    int fo = state.fade_out_frames;
    int total = state.total_frames;

    if (fi > 0 && idx < fi) {
        double t = std::clamp(idx / static_cast<double>(std::max(1, fi)), 0.0, 1.0);
        fade_alpha = std::max(fade_alpha, 1.0 - ease(t));
    }
    if (fo > 0 && total > 0 && idx >= std::max(0, total - fo)) {
        double t = std::clamp((idx - (total - fo)) / static_cast<double>(std::max(1, fo)), 0.0, 1.0);
        fade_alpha = std::max(fade_alpha, ease(t));
    }

    // Determine colors based on speaker
    auto& fg_colors_for_frame = slot.fg_colors;
    fg_colors_for_frame = state.fg_colors;
    std::optional<CircularParams> circular_params_for_frame = state.default_circular_params;

    if (!state.speaker_segments.empty()) {
        double t = state.seek_seconds + (idx / static_cast<double>(state.rate));

        // Segments are sorted by start time, so the last one starting at or
        // before `t` is a binary search rather than a scan of the whole file.
        int pos_idx = static_cast<int>(std::upper_bound(
            state.speaker_segment_starts.begin(),
            state.speaker_segment_starts.end(), t)
            - state.speaker_segment_starts.begin()) - 1;

        Color neutral_color(1, 1, 1, 0.0);
        Color active_color = state.fg_colors[0];
        std::optional<CircularParams> active_layout;

        if (pos_idx >= 0 && pos_idx < static_cast<int>(state.speaker_segments.size())) {
            const auto& seg = state.speaker_segments[pos_idx];
            if (t < seg.end) {
                auto it = state.speaker_color_map.find(seg.speaker);
                if (it != state.speaker_color_map.end()) {
                    active_color = it->second;
                }
                auto lit = state.speaker_layout_map.find(seg.speaker);
                if (lit != state.speaker_layout_map.end()) {
                    active_layout = lit->second;
                }
            } else {
                std::string prev_speaker = seg.speaker;
                int next_idx = pos_idx + 1;
                if (next_idx < static_cast<int>(state.speaker_segments.size())) {
                    const auto& next_seg = state.speaker_segments[next_idx];
                    if (next_seg.speaker == prev_speaker) {
                        auto it = state.speaker_color_map.find(prev_speaker);
                        if (it != state.speaker_color_map.end()) active_color = it->second;
                        auto lit = state.speaker_layout_map.find(prev_speaker);
                        if (lit != state.speaker_layout_map.end()) active_layout = lit->second;
                    } else {
                        active_color = neutral_color;
                    }
                } else {
                    auto it = state.speaker_color_map.find(prev_speaker);
                    if (it != state.speaker_color_map.end()) active_color = it->second;
                    auto lit = state.speaker_layout_map.find(prev_speaker);
                    if (lit != state.speaker_layout_map.end()) active_layout = lit->second;
                }
            }
        } else {
            active_color = neutral_color;
        }

        if (active_layout) {
            circular_params_for_frame = active_layout;
        }

        fg_colors_for_frame.clear();
        for (size_t i = 0; i < state.envs.size(); ++i) {
            fg_colors_for_frame.push_back(active_color);
        }
    }

    draw_env_into(slot, denvs, fg_colors_for_frame, state.bg_color,
             state.width, state.height, state.bg_surface, state.bg_needs_clear,
             state.rect_norm, state.bar_len_ratios, fade_alpha, state.circular,
             circular_params_for_frame);

    slot.index = idx;
}

// Parse SRTX timestamp
double parse_timestamp(const std::string& ts) {
    std::regex re(R"((\d{2}):(\d{2}):(\d{2}),(\d{3}))");
    std::smatch m;
    if (!std::regex_match(ts, m, re)) {
        throw std::runtime_error("Invalid timestamp: " + ts);
    }
    int hh = std::stoi(m[1]);
    int mm = std::stoi(m[2]);
    int ss = std::stoi(m[3]);
    int ms = std::stoi(m[4]);
    return 3600.0 * hh + 60.0 * mm + ss + ms / 1000.0;
}

// Parse SRTX file
std::vector<SpeakerSegment> parse_srtx_segments(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open SRTX file: " + path);

    std::vector<std::string> lines;
    std::string line;
    while (std::getline(file, line)) {
        lines.push_back(line);
    }

    std::vector<SpeakerSegment> segments;
    std::regex time_re(R"((\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3}))");

    for (size_t i = 0; i < lines.size(); ++i) {
        std::string trimmed = lines[i];
        trimmed.erase(0, trimmed.find_first_not_of(" \t\r\n"));
        trimmed.erase(trimmed.find_last_not_of(" \t\r\n") + 1);

        if (trimmed.empty()) continue;

        bool is_number = true;
        for (char c : trimmed) {
            if (!std::isdigit(static_cast<unsigned char>(c))) {
                is_number = false;
                break;
            }
        }
        if (is_number) continue;

        std::smatch m;
        if (!std::regex_match(trimmed, m, time_re)) continue;

        double start_s = parse_timestamp(m[1]);
        double end_s = parse_timestamp(m[2]);

        std::string speaker = "Unknown";
        size_t j = i + 1;
        while (j < lines.size()) {
            std::string next = lines[j];
            next.erase(0, next.find_first_not_of(" \t\r\n"));
            next.erase(next.find_last_not_of(" \t\r\n") + 1);
            if (!next.empty()) {
                speaker = next;
                break;
            }
            ++j;
        }

        segments.push_back({start_s, end_s, speaker});

        i = j;
        while (i < lines.size()) {
            std::string next = lines[i];
            next.erase(0, next.find_first_not_of(" \t\r\n"));
            next.erase(next.find_last_not_of(" \t\r\n") + 1);
            if (next.empty()) break;
            ++i;
        }
    }

    std::sort(segments.begin(), segments.end(), [](const SpeakerSegment& a, const SpeakerSegment& b) {
        return a.start < b.start;
    });

    std::vector<SpeakerSegment> merged;
    for (const auto& seg : segments) {
        if (merged.empty()) {
            merged.push_back(seg);
        } else {
            auto& last = merged.back();
            if (seg.speaker == last.speaker && std::abs(seg.start - last.end) < 1e-6) {
                last.end = seg.end;
            } else {
                merged.push_back(seg);
            }
        }
    }

    return merged;
}

// HSV to RGB conversion
Color hsv_to_rgb(double h, double s, double v) {
    int i = static_cast<int>(h * 6);
    double f = h * 6 - i;
    double p = v * (1 - s);
    double q = v * (1 - f * s);
    double t = v * (1 - (1 - f) * s);

    switch (i % 6) {
        case 0: return Color(v, t, p);
        case 1: return Color(q, v, p);
        case 2: return Color(p, v, t);
        case 3: return Color(p, q, v);
        case 4: return Color(t, p, v);
        case 5: return Color(v, p, q);
    }
    return Color(v, t, p);
}

// Build speaker color map
std::map<std::string, Color> build_speaker_color_map(
    const std::vector<SpeakerSegment>& segments,
    const Color& base1, const Color& base2
) {
    std::vector<std::string> labels;
    std::set<std::string> seen;
    for (const auto& seg : segments) {
        if (seen.find(seg.speaker) == seen.end()) {
            seen.insert(seg.speaker);
            labels.push_back(seg.speaker);
        }
    }

    std::map<std::string, Color> cmap;
    std::regex number_re(R"((?:^|\b)(?:Speaker\s*)?(\d+)(?:\b|$))", std::regex::icase);

    std::vector<Color> base_colors = {base1, base2};

    for (const auto& label : labels) {
        std::smatch m;
        if (std::regex_search(label, m, number_re)) {
            int idx = std::stoi(m[1]) - 1;
            if (idx >= 0 && idx < static_cast<int>(base_colors.size())) {
                cmap[label] = base_colors[idx];
            }
        }
    }

    std::vector<std::string> remaining;
    for (const auto& label : labels) {
        if (cmap.find(label) == cmap.end()) {
            remaining.push_back(label);
        }
    }

    int total = static_cast<int>(remaining.size());
    for (int k = 0; k < total; ++k) {
        double h = static_cast<double>(k) / std::max(1, total);
        cmap[remaining[k]] = hsv_to_rgb(h, 0.6, 0.9);
    }

    return cmap;
}

// Parse color string
Color parse_color(const std::string& s) {
    std::vector<double> parts;
    std::istringstream iss(s);
    std::string token;
    while (std::getline(iss, token, ',')) {
        parts.push_back(std::stod(token));
    }
    if (parts.size() < 3) {
        fatal("Color format: r,g,b (values in [0,1])");
    }
    return Color(parts[0], parts[1], parts[2], parts.size() > 3 ? parts[3] : 1.0);
}

// Progress bar
class ProgressBar {
    int total;
    int current = 0;
    std::chrono::steady_clock::time_point start_time;
    std::chrono::steady_clock::time_point last_draw;

public:
    ProgressBar(int total_) : total(std::max(1, total_)),
        start_time(std::chrono::steady_clock::now()),
        last_draw(start_time - std::chrono::seconds(1)) {}

    // Called from the writer thread only. Redrawing on every single frame was
    // pure overhead on the hot path, so repaint at most ~20x per second.
    void update(int n = 1) {
        current += n;
        auto now = std::chrono::steady_clock::now();
        if (current < total &&
            now - last_draw < std::chrono::milliseconds(50)) {
            return;
        }
        last_draw = now;

        int pct = (current * 100) / total;
        auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - start_time).count();
        double rate = elapsed > 0 ? static_cast<double>(current) / elapsed : 0;
        int eta = rate > 0 ? static_cast<int>((total - current) / rate) : 0;

        std::cerr << "\r" << std::setw(3) << pct << "% |";
        int bar_width = 40;
        int filled = (current * bar_width) / total;
        for (int i = 0; i < bar_width; ++i) {
            std::cerr << (i < filled ? "█" : " ");
        }
        std::cerr << "| " << current << "/" << total << " [" << elapsed << "s<" << eta << "s]   ";
        std::cerr.flush();
    }

    void finish() {
        std::cerr << std::endl;
    }
};

// Recycles a fixed set of render slots between the workers and the writer.
// Acquiring blocks when every slot is in flight, which is what bounds memory
// and applies backpressure when FFmpeg is the slower end of the pipe.
class SlotPool {
    std::vector<RenderSlot*> free_list;
    std::mutex mtx;
    std::condition_variable cv;
    bool aborted = false;

public:
    explicit SlotPool(const std::vector<std::unique_ptr<RenderSlot>>& slots) {
        free_list.reserve(slots.size());
        for (const auto& s : slots) free_list.push_back(s.get());
    }

    // Returns nullptr once the run is shutting down.
    RenderSlot* acquire() {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [&]() { return aborted || !free_list.empty(); });
        if (aborted) return nullptr;
        RenderSlot* s = free_list.back();
        free_list.pop_back();
        return s;
    }

    void release(RenderSlot* s) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            free_list.push_back(s);
        }
        cv.notify_one();
    }

    // Frees workers parked on an empty pool so shutdown can't hang.
    void abort() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            aborted = true;
        }
        cv.notify_all();
    }
};

// Workers finish frames out of order; FFmpeg needs them in order. Completed
// slots land here and the writer pulls them one index at a time.
class OrderedSink {
    std::map<int, RenderSlot*> ready;
    std::mutex mtx;
    std::condition_variable cv;
    int next_frame = 0;
    bool aborted = false;

public:
    void publish(RenderSlot* slot) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            ready[slot->index] = slot;
        }
        cv.notify_all();
    }

    // Blocks until frame `next_frame` is available. Returns nullptr if the run
    // was aborted (e.g. FFmpeg died and the pipe went away).
    RenderSlot* wait_next() {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [&]() { return aborted || ready.count(next_frame) > 0; });
        if (aborted) return nullptr;
        auto it = ready.find(next_frame);
        RenderSlot* slot = it->second;
        ready.erase(it);
        ++next_frame;
        return slot;
    }

    void abort() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            aborted = true;
        }
        cv.notify_all();
    }
};

// Main visualization function (OPTIMIZED with raw frame piping)
void visualize(
    const std::string& audio,
    const std::string& tmp_dir,
    const std::string& out,
    std::optional<double> seek,
    std::optional<double> duration,
    int rate,
    int bars,
    double speed,
    double time_amt,
    double oversample,
    const Color& fg_color,
    const Color& fg_color2,
    const Color& bg_color,
    int width, int height,
    bool stereo,
    const std::optional<std::string>& bg_image,
    std::optional<std::array<double, 4>> rect,
    std::pair<double, double> bar_ratio,
    std::optional<double> inward,
    std::optional<double> outward,
    double fade_in,
    double fade_out,
    const std::string& fade_easing,
    const std::optional<std::string>& srtx,
    bool circular,
    std::optional<std::array<double, 3>> circular_center,
    double circular_amp_span,
    const std::map<std::string, std::array<double, 3>>& speaker_centers,
    int jobs,
    const std::string& preset
) {
    // Read audio
    int channels = 1;
    auto [samples, sr] = read_audio(audio, seek, duration, channels);

    // Convert to wavs
    std::vector<std::vector<float>> wavs;
    if (stereo) {
        if (channels != 2) {
            fatal("stereo requires stereo audio file");
        }
        std::vector<float> left, right;
        for (size_t i = 0; i < samples.size(); i += 2) {
            left.push_back(samples[i]);
            if (i + 1 < samples.size()) right.push_back(samples[i + 1]);
        }
        wavs.push_back(std::move(left));
        wavs.push_back(std::move(right));
    } else {
        std::vector<float> mono;
        if (channels == 1) {
            mono = samples;
        } else {
            mono.resize(samples.size() / channels);
            for (size_t i = 0; i < mono.size(); ++i) {
                float sum = 0;
                for (int c = 0; c < channels; ++c) {
                    sum += samples[i * channels + c];
                }
                mono[i] = sum / channels;
            }
        }
        wavs.push_back(std::move(mono));
    }

    // Normalize
    for (auto& wav : wavs) {
        double sum = 0, sum_sq = 0;
        for (float v : wav) {
            sum += v;
            sum_sq += v * v;
        }
        double n = wav.size();
        double mean = sum / n;
        double variance = sum_sq / n - mean * mean;
        double std_dev = std::sqrt(std::max(variance, 1e-10));
        for (float& v : wav) {
            v = static_cast<float>(v / std_dev);
        }
    }

    int window = static_cast<int>(sr * time_amt / bars);
    int stride = static_cast<int>(window / oversample);

    std::vector<std::vector<float>> envs;
    for (const auto& wav : wavs) {
        auto env = envelope(wav, window, stride, jobs);
        std::vector<float> padded(bars / 2, 0.0f);
        padded.insert(padded.end(), env.begin(), env.end());
        for (int i = 0; i < 2 * bars; ++i) padded.push_back(0.0f);
        envs.push_back(std::move(padded));
    }

    double audio_duration = static_cast<double>(wavs[0].size()) / sr;
    int frames = static_cast<int>(rate * audio_duration);
    auto smooth = hanning(bars);

    int fade_in_frames = static_cast<int>(std::max(0.0, fade_in) * rate);
    int fade_out_frames = static_cast<int>(std::max(0.0, fade_out) * rate);

    // Load background image
    cairo_surface_t* bg_surface = nullptr;
    bool bg_needs_clear = false;
    if (bg_image) {
        std::string tmp_png = tmp_dir + "/bg_temp.png";
        try {
            exec_command({"magick", *bg_image, "-resize", std::to_string(width) + "x" + std::to_string(height) + "^",
                         "-gravity", "center", "-extent", std::to_string(width) + "x" + std::to_string(height),
                         tmp_png}, false);
            bg_surface = cairo_image_surface_create_from_png(tmp_png.c_str());
            if (cairo_surface_status(bg_surface) != CAIRO_STATUS_SUCCESS) {
                cairo_surface_destroy(bg_surface);
                bg_surface = nullptr;
                fatal("Failed to load background image: " + *bg_image);
            }
            // Decide once whether frames need clearing before the background is
            // painted, so the per-frame path stays as cheap as possible.
            if (cairo_image_surface_get_format(bg_surface) == CAIRO_FORMAT_ARGB32) {
                cairo_surface_flush(bg_surface);
                const unsigned char* d = cairo_image_surface_get_data(bg_surface);
                int bstride = cairo_image_surface_get_stride(bg_surface);
                int bw = cairo_image_surface_get_width(bg_surface);
                int bh = cairo_image_surface_get_height(bg_surface);
                for (int y = 0; y < bh && !bg_needs_clear; ++y) {
                    const uint32_t* row = reinterpret_cast<const uint32_t*>(d + static_cast<size_t>(y) * bstride);
                    for (int x = 0; x < bw; ++x) {
                        if ((row[x] >> 24) != 0xFF) { bg_needs_clear = true; break; }
                    }
                }
            }
        } catch (const std::exception& e) {
            fatal(std::string("Failed to process background image: ") + e.what());
        }
    }

    double pos_factor = (sr / rate) / stride / bars;

    if (inward || outward) {
        double top = outward ? *outward : bar_ratio.first;
        double bottom = inward ? *inward : bar_ratio.second;
        bar_ratio = {top, bottom};
    }

    std::optional<std::array<double, 4>> rect_norm;
    if (rect) {
        double rx = (*rect)[0] / width;
        double ry = (*rect)[1] / height;
        double rw = (*rect)[2] / width;
        double rh = (*rect)[3] / height;
        rect_norm = {{
            std::clamp(rx, 0.0, 1.0),
            std::clamp(ry, 0.0, 1.0),
            std::clamp(rw, 0.0, 1.0),
            std::clamp(rh, 0.0, 1.0)
        }};
    }

    // Parse SRTX if provided
    std::vector<SpeakerSegment> speaker_segments;
    std::map<std::string, Color> speaker_color_map;
    if (srtx) {
        speaker_segments = parse_srtx_segments(*srtx);
        speaker_color_map = build_speaker_color_map(speaker_segments, fg_color, fg_color2);
    }

    // Prepare circular params
    std::optional<CircularParams> default_circular_params;
    std::map<std::string, CircularParams> speaker_layout_map;

    if (circular) {
        double rx = 0.0, ry = 0.0, rw = 1.0, rh = 1.0;
        if (rect_norm) {
            rx = (*rect_norm)[0];
            ry = (*rect_norm)[1];
            rw = (*rect_norm)[2];
            rh = (*rect_norm)[3];
        }

        auto norm_xy = [&](double x_px, double y_px) -> std::pair<double, double> {
            return {
                rx + (x_px / width) * rw,
                ry + (y_px / height) * rh
            };
        };

        if (circular_center) {
            auto [cx_n, cy_n] = norm_xy((*circular_center)[0], (*circular_center)[1]);
            double r_n = ((*circular_center)[2] / std::min(width, height)) * std::min(rw, rh);
            default_circular_params = CircularParams{cx_n, cy_n, r_n, circular_amp_span};
        } else {
            default_circular_params = CircularParams{
                rx + 0.5 * rw,
                ry + 0.5 * rh,
                0.33 * std::min(rw, rh),
                circular_amp_span
            };
        }

        for (const auto& [label, coords] : speaker_centers) {
            auto [cx_n, cy_n] = norm_xy(coords[0], coords[1]);
            double r_n = (coords[2] / std::min(width, height)) * std::min(rw, rh);
            speaker_layout_map[label] = CircularParams{cx_n, cy_n, r_n, circular_amp_span};
        }
    }

    // Prepare render state
    RenderState state;
    state.envs = envs;
    state.rate = rate;
    state.bars = bars;
    state.speed = speed;
    state.smooth = smooth;
    state.fg_colors = {fg_color, fg_color2};
    state.bg_color = bg_color;
    state.width = width;
    state.height = height;
    state.pos_factor = pos_factor;
    state.bg_surface = bg_surface;
    state.bg_needs_clear = bg_needs_clear;
    state.rect_norm = rect_norm;
    state.bar_len_ratios = bar_ratio;
    state.total_frames = frames;
    state.fade_in_frames = fade_in_frames;
    state.fade_out_frames = fade_out_frames;
    state.fade_elastic = (fade_easing == "elastic");
    state.speaker_segments = speaker_segments;
    state.speaker_segment_starts.reserve(speaker_segments.size());
    for (const auto& seg : speaker_segments) state.speaker_segment_starts.push_back(seg.start);
    state.speaker_color_map = speaker_color_map;
    state.speaker_layout_map = speaker_layout_map;
    state.seek_seconds = seek.value_or(0.0);
    state.circular = circular;
    state.default_circular_params = default_circular_params;

    std::cout << "Rendering " << frames << " frames with " << jobs << " worker(s) (optimized)..." << std::endl;

    // Build FFmpeg command for piped raw video input. Surfaces are opaque, so
    // bgr0 tells swscale to ignore the padding byte instead of carrying an
    // alpha channel it would only discard.
    std::ostringstream ffmpeg_cmd;
    ffmpeg_cmd << "ffmpeg -y -loglevel warning "
               << "-f rawvideo -pix_fmt bgr0 "
               << "-s " << width << "x" << height << " "
               << "-r " << rate << " "
               << "-i - ";

    // Audio input
    if (seek) {
        ffmpeg_cmd << "-ss " << *seek << " ";
    }
    ffmpeg_cmd << "-i '" << audio << "' ";
    if (duration) {
        ffmpeg_cmd << "-t " << *duration << " ";
    }

    // Output options
    ffmpeg_cmd << "-c:v libx264 -preset " << preset << " -crf 20 -pix_fmt yuv420p "
               << "-c:a aac -b:a 192k "
               << "-shortest -movflags +faststart "
               << "'" << out << "'";

    // A dead FFmpeg must surface as a write error, not as SIGPIPE killing us
    // mid-render.
    signal(SIGPIPE, SIG_IGN);

    FILE* ffmpeg_pipe = popen(ffmpeg_cmd.str().c_str(), "w");
    if (!ffmpeg_pipe) {
        fatal("Failed to open FFmpeg pipe");
    }
    // Frames are written whole, so stdio's buffer would only add a copy.
    setvbuf(ffmpeg_pipe, nullptr, _IONBF, 0);
    int ffmpeg_fd = fileno(ffmpeg_pipe);

    // One slot per worker keeps everyone busy; the extras absorb the jitter of
    // frames completing out of order. Capped so 4K runs stay reasonable.
    const size_t frame_bytes = static_cast<size_t>(width) * height * 4;
    const size_t mem_cap = 512u * 1024 * 1024;
    int slot_count = std::clamp(jobs + 4, 2,
        std::max(2, static_cast<int>(mem_cap / std::max<size_t>(frame_bytes, 1))));

    std::vector<std::unique_ptr<RenderSlot>> slots;
    slots.reserve(slot_count);
    for (int i = 0; i < slot_count; ++i) {
        slots.push_back(std::make_unique<RenderSlot>());
        slots.back()->init(width, height);
        if (cairo_surface_status(slots.back()->surface) != CAIRO_STATUS_SUCCESS) {
            fatal("Failed to allocate render surface (frame too large?)");
        }
    }

    SlotPool pool(slots);
    OrderedSink sink;
    ProgressBar progress(frames);
    std::atomic<int> next_index{0};
    std::atomic<bool> failed{false};

    // Render workers. Each grabs a slot *before* claiming a frame index, which
    // guarantees whoever holds the lowest outstanding index can always make
    // progress -- so the pool can never deadlock against the writer.
    std::vector<std::thread> workers;
    workers.reserve(jobs);
    for (int w = 0; w < jobs; ++w) {
        workers.emplace_back([&]() {
            while (!failed.load(std::memory_order_relaxed)) {
                RenderSlot* slot = pool.acquire();
                if (!slot) break;  // shutting down
                int idx = next_index.fetch_add(1);
                if (idx >= frames) {
                    pool.release(slot);
                    break;
                }
                render_frame_into(idx, state, *slot);
                sink.publish(slot);
            }
        });
    }

    // Writer thread is this thread: pull frames in order and stream them to
    // FFmpeg while the workers keep rendering ahead. Rendering and encoding now
    // overlap instead of taking turns.
    for (int i = 0; i < frames; ++i) {
        RenderSlot* slot = sink.wait_next();
        if (!slot) break;

        bool ok = true;
        if (slot->stride == width * 4) {
            // Cairo packs 32bpp rows tightly, so the whole frame is one write.
            const unsigned char* p = slot->pixels;
            size_t left = frame_bytes;
            while (left > 0) {
                ssize_t n = write(ffmpeg_fd, p, left);
                if (n <= 0) { ok = false; break; }
                p += n;
                left -= static_cast<size_t>(n);
            }
        } else {
            for (int y = 0; y < height && ok; ++y) {
                const unsigned char* p = slot->pixels + static_cast<size_t>(y) * slot->stride;
                size_t left = static_cast<size_t>(width) * 4;
                while (left > 0) {
                    ssize_t n = write(ffmpeg_fd, p, left);
                    if (n <= 0) { ok = false; break; }
                    p += n;
                    left -= static_cast<size_t>(n);
                }
            }
        }

        pool.release(slot);
        if (!ok) {
            failed.store(true, std::memory_order_relaxed);
            sink.abort();
            break;
        }
        progress.update();
    }

    // Drain the workers before tearing down the slots they draw into.
    next_index.store(frames);
    pool.abort();
    sink.abort();
    for (auto& w : workers) w.join();

    progress.finish();

    int status = pclose(ffmpeg_pipe);
    if (status != 0) {
        if (bg_surface) cairo_surface_destroy(bg_surface);
        fatal("FFmpeg failed to encode the video.");
    }

    if (bg_surface) {
        cairo_surface_destroy(bg_surface);
    }

    std::cout << "Done! Output: " << out << std::endl;
}

// Print usage
void print_usage() {
    std::cout << R"(
seewav - Generate a nice mp4 animation from an audio file. (OPTIMIZED)

Usage: seewav [options] <audio> [output]

Arguments:
  audio                 Path to audio file
  output                Path to output file (default: ./out.mp4)

Options:
  -r, --rate N          Video framerate (default: 60)
  --stereo              Create 2 waveforms for stereo files
  -c, --color R,G,B     Color of the bars as r,g,b in [0,1] (default: 0.03,0.6,0.3)
  -c2, --color2 R,G,B   Color of second waveform (default: 0.5,0.3,0.6)
  --white               Use white background (default: black)
  -B, --bars N          Number of bars on video (default: 50)
  -O, --oversample N    Lower values feel less reactive (default: 4)
  -T, --time N          Amount of audio shown per frame (default: 0.4)
  -S, --speed N         Transition speed between frames (default: 4)
  -W, --width N         Width in pixels (default: 480)
  -H, --height N        Height in pixels (default: 300)
  -s, --seek N          Seek to time in seconds
  -d, --duration N      Duration in seconds from seek
  --bg-image PATH       Path to background image
  --rect X Y W H        Rectangle where waveform is drawn (pixels)
  --bar-ratio TOP BOT   Length ratios for top/bottom segments
  --inward N            Override inward segment ratio
  --outward N           Override outward segment ratio
  --fade-in N           Fade-in duration in seconds
  --fade-out N          Fade-out duration in seconds
  --fade-easing TYPE    Easing function: linear, elastic
  --srtx PATH           Path to SRTX subtitle file for speaker colors
  --circular            Draw bars in circular layout
  --circular-center X Y R   Default circular center and radius (pixels)
  --circular-amp-span N     Amplitude span for circular bars (default: 0.30)
  --speaker-center LABEL X Y R   Map speaker to circular position
  -j, --jobs N          Number of parallel workers (default: CPU count)
  --preset NAME         x264 encoding preset (default: medium). Encoding is
                        usually the bottleneck, so 'veryfast' or 'superfast'
                        cut total time noticeably at some quality/size cost.
  -h, --help            Show this help message
)" << std::endl;
}

int main(int argc, char* argv[]) {
    // Default values
    int rate = 60;
    bool stereo = false;
    Color fg_color(0.03, 0.6, 0.3);
    Color fg_color2(0.5, 0.3, 0.6);
    bool white_bg = false;
    int bars = 50;
    double oversample = 4.0;
    double time_amt = 0.4;
    double speed = 4.0;
    int width = 480;
    int height = 300;
    std::optional<double> seek;
    std::optional<double> duration;
    std::optional<std::string> bg_image;
    std::optional<std::array<double, 4>> rect;
    std::pair<double, double> bar_ratio = {1.0, 1.0};
    std::optional<double> inward;
    std::optional<double> outward;
    double fade_in = 0.0;
    double fade_out = 0.0;
    std::string fade_easing = "linear";
    std::optional<std::string> srtx;
    bool circular = false;
    std::optional<std::array<double, 3>> circular_center;
    double circular_amp_span = 0.30;
    std::map<std::string, std::array<double, 3>> speaker_centers;
    int jobs = std::thread::hardware_concurrency();
    if (jobs == 0) jobs = 1;
    std::string preset = "medium";  // x264 default; --preset trades quality for speed

    std::string audio_path;
    std::string out_path = "out.mp4";

    // Parse arguments
    std::vector<std::string> args(argv + 1, argv + argc);
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& arg = args[i];

        if (arg == "-h" || arg == "--help") {
            print_usage();
            return 0;
        } else if (arg == "-r" || arg == "--rate") {
            rate = std::stoi(args[++i]);
        } else if (arg == "--stereo") {
            stereo = true;
        } else if (arg == "-c" || arg == "--color") {
            fg_color = parse_color(args[++i]);
        } else if (arg == "-c2" || arg == "--color2") {
            fg_color2 = parse_color(args[++i]);
        } else if (arg == "--white") {
            white_bg = true;
        } else if (arg == "-B" || arg == "--bars") {
            bars = std::stoi(args[++i]);
        } else if (arg == "-O" || arg == "--oversample") {
            oversample = std::stod(args[++i]);
        } else if (arg == "-T" || arg == "--time") {
            time_amt = std::stod(args[++i]);
        } else if (arg == "-S" || arg == "--speed") {
            speed = std::stod(args[++i]);
        } else if (arg == "-W" || arg == "--width") {
            width = std::stoi(args[++i]);
        } else if (arg == "-H" || arg == "--height") {
            height = std::stoi(args[++i]);
        } else if (arg == "-s" || arg == "--seek") {
            seek = std::stod(args[++i]);
        } else if (arg == "-d" || arg == "--duration") {
            duration = std::stod(args[++i]);
        } else if (arg == "--bg-image") {
            bg_image = args[++i];
        } else if (arg == "--rect") {
            rect = {{std::stod(args[++i]), std::stod(args[++i]), std::stod(args[++i]), std::stod(args[++i])}};
        } else if (arg == "--bar-ratio") {
            bar_ratio = {std::stod(args[++i]), std::stod(args[++i])};
        } else if (arg == "--inward") {
            inward = std::stod(args[++i]);
        } else if (arg == "--outward") {
            outward = std::stod(args[++i]);
        } else if (arg == "--fade-in") {
            fade_in = std::stod(args[++i]);
        } else if (arg == "--fade-out") {
            fade_out = std::stod(args[++i]);
        } else if (arg == "--fade-easing") {
            fade_easing = args[++i];
        } else if (arg == "--srtx") {
            srtx = args[++i];
        } else if (arg == "--circular") {
            circular = true;
        } else if (arg == "--circular-center") {
            circular_center = {{std::stod(args[++i]), std::stod(args[++i]), std::stod(args[++i])}};
        } else if (arg == "--circular-amp-span") {
            circular_amp_span = std::stod(args[++i]);
        } else if (arg == "--speaker-center") {
            std::string label = args[++i];
            double x = std::stod(args[++i]);
            double y = std::stod(args[++i]);
            double r = std::stod(args[++i]);
            speaker_centers[label] = {{x, y, r}};
        } else if (arg == "-j" || arg == "--jobs") {
            jobs = std::stoi(args[++i]);
        } else if (arg == "--preset") {
            preset = args[++i];
        } else if (arg[0] != '-') {
            if (audio_path.empty()) {
                audio_path = arg;
            } else {
                out_path = arg;
            }
        } else {
            std::cerr << "Unknown option: " << arg << std::endl;
            return 1;
        }
    }

    if (audio_path.empty()) {
        std::cerr << "Error: audio file is required" << std::endl;
        print_usage();
        return 1;
    }

    Color bg_color = white_bg ? Color(1, 1, 1) : Color(0, 0, 0);

    // Create temp directory
    std::string tmp_dir = std::filesystem::temp_directory_path().string() + "/seewav_" + std::to_string(std::time(nullptr));
    std::filesystem::create_directories(tmp_dir);

    try {
        visualize(
            audio_path, tmp_dir, out_path,
            seek, duration,
            rate, bars, speed, time_amt, oversample,
            fg_color, fg_color2, bg_color,
            width, height, stereo,
            bg_image, rect, bar_ratio,
            inward, outward,
            fade_in, fade_out, fade_easing,
            srtx, circular, circular_center, circular_amp_span,
            speaker_centers, jobs, preset
        );
    } catch (const std::exception& e) {
        fatal(e.what());
    }

    // Clean up temp directory
    std::filesystem::remove_all(tmp_dir);

    return 0;
}
