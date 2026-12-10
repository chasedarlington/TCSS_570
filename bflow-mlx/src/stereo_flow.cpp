#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <mlx/mlx.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "bflow/bflow_net.hpp"
#include "bflow/config.hpp"
#include "bflow/voxelizer.hpp"
#include "bflow/flow_files.hpp"
#include "bflow/workload.hpp"

namespace fs = std::filesystem;
namespace mx = mlx::core;
using Time = std::int64_t;
using Clock = std::chrono::steady_clock;

namespace settings {
constexpr int required_paths = 6;
constexpr std::string_view debug_flag = "--debug";
constexpr std::string_view sensor = "Prophesee Gen4 CD";
constexpr char tf32_setting[] = "MLX_ENABLE_TF32";

constexpr int width = bflow::Config::sensor_width;
constexpr int height = bflow::Config::sensor_height;
constexpr int scale = 2;
constexpr int panel_width = width / scale;
constexpr int panel_height = height / scale;
constexpr int video_width = 2 * panel_width;
constexpr int fps = 25;
constexpr Time us_per_second = 1'000'000;
constexpr double us_per_ms = 1'000.0;
constexpr Time frame_us = us_per_second / fps;
constexpr Time read_block_us = us_per_second;
constexpr Time stride_us = bflow::Config::reference_stride_us;
constexpr Time residual_slice_us = 10'000;
constexpr Time bin_us = bflow::Config::bin_us;
constexpr int iterations = bflow::BFlowConfig::default_iterations;
constexpr int bins = bflow::BFlowConfig::input_bins;
constexpr Time history_us = bflow::Config::history_us;
constexpr Time future_us = bflow::Config::future_us;
constexpr int support_radius_px = 6;
constexpr int support_saturation = 12;
constexpr double minimum_track_opacity = 0.12;
constexpr int max_alpha = 255;
constexpr int legend_width = 124;
constexpr int legend_height = 8;

constexpr int text_x = 8;
constexpr int text_y = 15;
constexpr int text_spacing = 16;
constexpr int hud_padding = 5;
constexpr double font_scale = 0.41;
constexpr int line_width = 1;
constexpr int tip_radius = 2;
constexpr int degree = bflow::BFlowConfig::bezier_degree;
constexpr int channels = bflow::BFlowConfig::control_channels;
constexpr std::array<int, 11> bernstein{
    1, 10, 45, 120, 210, 252, 210, 120, 45, 10, 1
};
constexpr auto polarity = bflow::PolarityEncoding::tum_vie;

constexpr int distance_type_l2 = 2;  // OpenCV's Euclidean distance selector.
const cv::Scalar black{0, 0, 0};
const cv::Scalar white{255, 255, 255};
const cv::Vec3b yellow{78, 211, 255};  // BGR
const cv::Vec3b positive_event{255, 0, 0};
const cv::Vec3b negative_event{0, 0, 255};
const int codec = cv::VideoWriter::fourcc('m', 'p', '4', 'v');

static_assert(degree + 1 == bernstein.size());
static_assert(channels == 2 * degree);
static_assert(us_per_second % fps == 0 && read_block_us % frame_us == 0);
}  // namespace settings

namespace {
using namespace settings;

using bflow::Controls;
using bflow::Window;
using IndexRange = bflow::EventIndexRange;
using Hud = std::vector<std::string>;

struct Options {
    fs::path left, right, weights, left_cache, right_cache, destination;
    fs::path schedule, metrics;
    std::string cache_key;
    bool debug = false;
    bool left_only = false;
    bool cache_only = false;
    bool compact_samples = false;
    bool clip_to_schedule = false;
    bool trust_legacy = false;
    int radius = support_radius_px;
    int saturation = support_saturation;
};

Options parse_options(int argc, char* argv[]) {
    if (argc < required_paths + 1) {
        throw std::invalid_argument(
            "Usage: bflow-stereo-flow LEFT.h5 RIGHT.h5 WEIGHTS LEFT_WINDOWS RIGHT_WINDOWS "
            "OUTPUT.mp4 [--debug] [--left-only] [--cache-only] [--use-render-samples] "
            "[--schedule CSV] [--clip-to-schedule] [--cache-key KEY] [--metrics DIR] "
            "[--support-radius PX] [--support-saturation COUNT] [--trust-legacy-cache]");
    }
    Options options;
    options.left = argv[1];
    options.right = argv[2];
    options.weights = argv[3];
    options.left_cache = argv[4];
    options.right_cache = argv[5];
    options.destination = argv[6];
    for (int index = required_paths + 1; index < argc; ++index) {
        const std::string_view arg = argv[index];
        const auto next = [&]() {
            if (++index >= argc) {
                throw std::invalid_argument("Missing value for " + std::string(arg));
            }
            return argv[index];
        };
        if (arg == debug_flag) options.debug = true;
        else if (arg == "--left-only") options.left_only = true;
        else if (arg == "--cache-only") options.cache_only = true;
        else if (arg == "--use-render-samples") options.compact_samples = true;
        else if (arg == "--clip-to-schedule") options.clip_to_schedule = true;
        else if (arg == "--trust-legacy-cache") options.trust_legacy = true;
        else if (arg == "--schedule") options.schedule = next();
        else if (arg == "--metrics") options.metrics = next();
        else if (arg == "--cache-key") options.cache_key = next();
        else if (arg == "--support-radius") options.radius = bflow::integer<int>(next());
        else if (arg == "--support-saturation") options.saturation = bflow::integer<int>(next());
        else throw std::invalid_argument("Unknown renderer option: " + std::string(arg));
    }
    if (options.destination.extension() != ".mp4" || options.radius < 0 ||
        options.radius >= height || options.saturation <= 0) {
        throw std::invalid_argument("Use an MP4 output, a valid support radius and a positive count");
    }
    if ((options.compact_samples && (!options.cache_only || options.cache_key.empty())) ||
        (options.clip_to_schedule && options.schedule.empty()) ||
        (!options.cache_key.empty() && !options.cache_only) ||
        (options.trust_legacy && !options.cache_key.empty())) {
        throw std::invalid_argument("Incompatible cache or schedule options");
    }
    return options;
}

struct Camera {
    std::string name;
    std::string_view label;
    fs::path recording;
    fs::path windows;
    bflow::Hdf5EventReader reader;
    bflow::EventSoA events;
    std::uint64_t block_first_index{};
    std::size_t cursor{};
    IndexRange input_indices{};
    std::vector<Controls> controls;
    std::string cache_key;

    Camera(std::string name_, std::string_view label_, fs::path input, fs::path cache)
        : name(std::move(name_)), label(label_), recording(std::move(input)),
          windows(std::move(cache)), reader(recording) {}

    void read_block(Time start, Time stop) {
        const auto indices = reader.indices(start, stop);
        events = reader.read(indices, polarity);
        block_first_index = indices.first;
        cursor = 0;
    }
};

std::string file_identity(const fs::path& path) {
    return fs::canonical(path).string() + "|" + std::to_string(fs::file_size(path)) +
           "|" + std::to_string(fs::last_write_time(path).time_since_epoch().count());
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::string decimal(double value, int precision) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << value;
    return out.str();
}

std::string seconds(Time time) {
    return decimal(static_cast<double>(time) / us_per_second, 3);
}

std::string index_range(std::uint64_t start, std::uint64_t stop) {
    return "[" + std::to_string(start) + ", " + std::to_string(stop) + ")";
}

void prepare_window(Camera& camera, Time ref, const bflow::BFlowNet* model,
                    const Options& options, std::optional<IndexRange> frozen_indices) {
    const Time first_center = ref - history_us;
    const Time last_center = ref + future_us;
    const auto [start, stop] =
        bflow::extended_time_window(first_center, last_center, bins);
    camera.input_indices = frozen_indices ? *frozen_indices : camera.reader.indices(start, stop);

    const auto path = bflow::prediction_path(camera.windows, ref);
    const bflow::Metadata identity{
        {"model", std::string(bflow::Config::model_name)}, {"tensor_layout", "NHWC"},
        {"cache_key", camera.cache_key}, {"camera", camera.name},
        {"reference_us", std::to_string(ref)},
    };

    if (fs::exists(path)) {
        const auto load_path = options.compact_samples ? bflow::samples_path(path) : path;
        auto [arrays, metadata] = mx::load_safetensors(load_path.string());
        if (!options.trust_legacy || metadata.contains("cache_key")) {
            for (const auto& [key, value] : identity) {
                bflow::require_metadata(metadata, key, value);
            }
        }
        if (options.compact_samples) {
            bflow::require_metadata(metadata, "sample_layout", bflow::sampled_layout);
            auto samples = mx::contiguous(arrays.at(bflow::sampled_controls_key));
            if (samples.shape() != mx::Shape{static_cast<int>(bflow::sample_points().size()), channels}
                || samples.dtype() != mx::float32) {
                throw std::runtime_error("Invalid render sample tensor: " + load_path.string());
            }
            mx::eval(samples);
            const auto* data = samples.data<float>();
            camera.controls.resize(bflow::sample_points().size());
            for (auto& controls : camera.controls) {
                std::copy_n(data, channels, controls.begin());
                data += channels;
                if (!std::all_of(controls.begin(), controls.end(),
                                 [](float value) { return std::isfinite(value); })) {
                    throw std::runtime_error("Nonfinite compact render controls");
                }
            }
        } else {
            camera.controls = bflow::sample_controls(arrays.at(bflow::controls_key));
        }
        return;
    }

    if (options.cache_only || !model) {
        throw std::runtime_error("Missing required cached prediction: " + path.string());
    }

    const auto input = [&] {
        const auto events = camera.reader.read(camera.input_indices, polarity);
        const auto voxels = bflow::voxelize(events, width, height, bins, first_center, last_center);
        return mx::array(voxels.begin(), {1, height, width, bins}, mx::float32);
    }();
    auto prediction = model->forward(input, iterations);
    mx::eval(prediction);
    camera.controls = bflow::sample_controls(prediction);
    bflow::save_tensor(path, bflow::controls_key, prediction, identity);
}

std::array<double, degree> basis(double tau) {
    std::array<double, degree> coefficients{};
    for (int i = 1; i <= degree; ++i) {
        coefficients[i - 1] =
            bernstein[i] * std::pow(1 - tau, degree - i) * std::pow(tau, i);
    }
    return coefficients;
}

cv::Point2d sensor_position(int x, int y, const Controls& controls,
                           const std::array<double, degree>& coefficients) {
    cv::Point2d point{x * 1.0, y * 1.0};
    for (int i = 0; i < degree; ++i) {
        point.x += controls[i] * coefficients[i];
        point.y += controls[i + degree] * coefficients[i];
    }
    return point;
}

cv::Point panel_position(const cv::Point2d& point, int display_scale) {
    return {cvRound(point.x / display_scale), cvRound(point.y / display_scale)};
}

bool inside_sensor(int x, int y) {
    return x >= 0 && x < width && y >= 0 && y < height;
}

struct Residual {
    std::optional<double> median;
    std::size_t count{};
};

Residual nearest_event_residual(const Camera& camera, Time ref,
                                   Time start, Time stop, std::size_t first,
                                   std::size_t end) {
    start = std::max(start, ref);
    stop = std::min(stop, ref + future_us);
    std::vector<float> distances;
    auto event_index = first;

    for (Time slice = start; slice < stop; slice += residual_slice_us) {
        const Time slice_end = std::min(slice + residual_slice_us, stop);
        const auto& events = camera.events;
        while (event_index < end && events.t_us[event_index] < slice) {
            ++event_index;
        }

        // distanceTransform measures distance to zero-valued pixels.
        cv::Mat mask(height, width, CV_8UC1, cv::Scalar{255});
        bool has_events = false;
        while (event_index < end && events.t_us[event_index] < slice_end) {
            const int x = static_cast<int>(events.x[event_index]);
            const int y = static_cast<int>(events.y[event_index]);
            if (inside_sensor(x, y)) {
                mask.at<std::uint8_t>(y, x) = 0;
                has_events = true;
            }
            ++event_index;
        }
        if (!has_events) {
            continue;
        }

        cv::Mat distance_map;
        cv::distanceTransform(mask, distance_map, distance_type_l2, cv::DIST_MASK_PRECISE);
        const Time mid = slice + (slice_end - slice) / 2;
        const auto coefficients = basis(static_cast<double>(mid - ref) / future_us);

        std::size_t point_index = 0;
        for (const auto& [x, y] : bflow::sample_points()) {
            const auto point =
                sensor_position(x, y, camera.controls[point_index++], coefficients);
            if (point.x >= 0 && point.x <= width - 1 &&
                point.y >= 0 && point.y <= height - 1) {
                distances.push_back(
                    distance_map.at<float>(cvRound(point.y), cvRound(point.x)));
            }
        }
    }

    if (distances.empty()) {
        return {};
    }

    auto middle = distances.begin() + distances.size() / 2;
    std::nth_element(distances.begin(), middle, distances.end());
    double median = *middle;
    if (distances.size() % 2 == 0) {
        median = (median + *std::max_element(distances.begin(), middle)) / 2;
    }
    return {median, distances.size()};
}

struct FrameStats {
    IndexRange frame_indices{};
    IndexRange input_indices{};
    std::size_t points{};
    std::size_t visible_points{};
    double mean_support{};
    Residual residual;
};

double event_support(const cv::Mat& summed, int x, int y, const Options& options) {
    const int l = std::max(0, x - options.radius);
    const int r = std::min(width, x + options.radius + 1);
    const int t = std::max(0, y - options.radius);
    const int b = std::min(height, y + options.radius + 1);
    const int count = summed.at<int>(b, r) - summed.at<int>(b, l)
                    - summed.at<int>(t, r) + summed.at<int>(t, l);
    return std::min(1.0, static_cast<double>(count) / options.saturation);
}

void apply_overlay(cv::Mat& panel, const cv::Mat& alpha) {
    for (int y = 0; y < panel.rows; ++y) {
        auto* rgb = panel.ptr<cv::Vec3b>(y);
        const auto* mask = alpha.ptr<std::uint8_t>(y);
        for (int x = 0; x < panel.cols; ++x) {
            if (const int level = mask[x]; level != 0) {
                for (int c = 0; c < 3; ++c) {
                    rgb[x][c] = static_cast<std::uint8_t>(
                        ((max_alpha - level) * rgb[x][c] + level * yellow[c]) / max_alpha);
                }
            }
        }
    }
}

FrameStats draw_panel(cv::Mat panel, Camera& camera, Time start, Time stop, Time mid,
                      std::optional<Time> ref, const Options& options) {
    const auto first = camera.cursor;
    const auto& events = camera.events;
    const bool draw = !panel.empty();
    const int display_scale = options.left_only ? 1 : scale;
    cv::Mat occupied;
    if (ref) {
        occupied = cv::Mat::zeros(height, width, CV_8UC1);
    }

    while (camera.cursor < events.size() && events.t_us[camera.cursor] < stop) {
        const auto i = camera.cursor++;
        const int x = static_cast<int>(events.x[i]);
        const int y = static_cast<int>(events.y[i]);
        if (inside_sensor(x, y)) {
            if (draw) {
                panel.at<cv::Vec3b>(y / display_scale, x / display_scale) =
                    events.polarity[i] > 0 ? positive_event : negative_event;
            }
            if (ref) {
                occupied.at<std::uint8_t>(y, x) = 1;
            }
        }
    }

    FrameStats stats;
    stats.frame_indices = {camera.block_first_index + first,
                           camera.block_first_index + camera.cursor};
    if (!ref) {
        return stats;
    }

    stats.points = camera.controls.size();
    stats.input_indices = camera.input_indices;
    const double tau = static_cast<double>(mid - *ref) / future_us;
    const auto current = basis(tau);
    const auto previous =
        basis(std::max(0.0, tau - static_cast<double>(frame_us) / future_us));
    cv::Mat integral;
    cv::integral(occupied, integral, CV_32S);
    cv::Mat alpha;
    if (draw) {
        alpha = cv::Mat::zeros(panel.rows, panel.cols, CV_8UC1);
    }
    std::size_t i = 0;
    double support_total = 0;
    for (const auto& [x, y] : bflow::sample_points()) {
        const auto& controls = camera.controls[i++];
        const auto pos = sensor_position(x, y, controls, current);
        const auto sx = cvRound(pos.x);
        const auto sy = cvRound(pos.y);
        if (!inside_sensor(sx, sy)) {
            continue;
        }
        const double support = event_support(integral, sx, sy, options);
        support_total += support;
        ++stats.visible_points;

        if (draw) {
            const auto tail = panel_position(sensor_position(x, y, controls, previous), display_scale);
            const auto tip = panel_position(pos, display_scale);
            const cv::Scalar opacity{max_alpha *
                (minimum_track_opacity + (1.0 - minimum_track_opacity) * support)};
            cv::line(alpha, tail, tip, opacity, line_width, cv::LINE_AA);
            cv::circle(alpha, tip, tip_radius, opacity, cv::FILLED, cv::LINE_AA);
        }
    }
    if (stats.visible_points) {
        stats.mean_support = support_total / stats.visible_points;
    }
    if (draw) {
        apply_overlay(panel, alpha);
    }
    if (options.debug) {
        stats.residual = nearest_event_residual(camera, *ref, start, stop, first, camera.cursor);
    }
    return stats;
}

Hud hud_lines(const Camera& camera, const FrameStats& stats, Time start, Time stop,
              Time mid, std::optional<Time> ref, Time number, Time total,
              const Options& options) {
    Hud lines{
        std::string(camera.label) + " | " + std::string(sensor) + " | clock " + seconds(mid) + " s",
    };
    if (ref) {
        lines.push_back("Ref " + seconds(*ref) + " s | offset " +
                        decimal(static_cast<double>(mid - *ref) / us_per_ms, 1) +
                        " ms | prediction " + std::to_string(number) +
                        " of " + std::to_string(total));
    } else {
        lines.push_back("Events only | reference and prediction n/a");
    }
    const auto [in_first, in_end] = stats.input_indices;
    const auto [frame_first, frame_end] = stats.frame_indices;
    lines.push_back("Frame events " + std::to_string(frame_end - frame_first) +
                    " | BFlow input events " +
                    (ref ? std::to_string(in_end - in_first) : "n/a") +
                    " | ref points " + std::to_string(stats.points));
    if (ref) {
        lines.push_back("Mean event support " +
                        (stats.visible_points ? decimal(stats.mean_support, 2) : "n/a") +
                        " | visible points " + std::to_string(stats.visible_points));
    }
    if (options.debug) {
        lines.push_back("Event integration [" + seconds(start) + ", " + seconds(stop) +
                        ") s | frame stride " + decimal(frame_us / us_per_ms, 1) +
                        " ms | ref stride " + decimal(stride_us / us_per_ms, 1) + " ms");
        lines.push_back("Frame source indices " + index_range(frame_first, frame_end));
        lines.push_back("BFlow source indices " + (ref ? index_range(in_first, in_end) : "n/a"));
        const auto& residual = stats.residual;
        lines.push_back(residual.median
            ? ("Nearest-event residual " + decimal(*residual.median, 2) +
               " px (median, n=" + std::to_string(residual.count) + ")")
            : "Nearest-event residual n/a (n=0)");
    }
    return lines;
}

void hud_line(cv::Mat& panel, const std::string& text, int row) {
    cv::putText(panel, text, {text_x, text_y + row * text_spacing},
                cv::FONT_HERSHEY_SIMPLEX, font_scale, white, line_width, cv::LINE_AA);
}

void draw_hud(cv::Mat panel, const Hud& lines, bool debug) {
    const int rows = static_cast<int>(lines.size());
    const int reserved = debug ? 2 : 0;  // Support legend and render timing.
    const int bottom = text_y + (rows + reserved - 1) * text_spacing + hud_padding;
    panel.rowRange(0, bottom).setTo(black);
    for (int i = 0; i < rows; ++i) {
        hud_line(panel, lines[i], i);
    }
    if (debug) {
        const int legend_y = text_y + rows * text_spacing - legend_height;
        for (int x = 0; x < legend_width; ++x) {
            const double value = static_cast<double>(x) / (legend_width - 1);
            const double opacity = minimum_track_opacity + (1.0 - minimum_track_opacity) * value;
            cv::line(panel, {text_x + x, legend_y},
                     {text_x + x, legend_y + legend_height},
                     cv::Scalar{yellow[0] * opacity, yellow[1] * opacity, yellow[2] * opacity});
        }
        cv::putText(panel, "event support: low to high",
                    {text_x + legend_width + text_x, text_y + rows * text_spacing},
                    cv::FONT_HERSHEY_SIMPLEX, font_scale, white, line_width, cv::LINE_AA);
    }
}

void frame_row(std::ostream& out, std::size_t frame, Time start, Time stop, Time mid,
               std::optional<Time> ref, Time number, const Camera& camera,
               const FrameStats& stats, bool debug, double draw_ms, double writer_ms) {
    const auto [first, end] = stats.frame_indices;
    const auto [input_first, input_end] = stats.input_indices;
    out << frame << ',' << camera.name << ',' << (debug ? "debug" : "default") << ','
        << start << ',' << stop << ',' << mid << ',';
    if (ref) {
        out << *ref << ',' << mid - *ref << ',' << number;
    } else {
        out << ",,";
    }
    out << ',' << first << ',' << end << ',' << end - first << ',';
    if (ref) {
        out << input_first << ',' << input_end << ',' << input_end - input_first;
    } else {
        out << ",,";
    }
    out << ',' << stats.points << ',' << stats.visible_points << ',';
    if (stats.visible_points) out << stats.mean_support;
    out << ',';
    if (stats.residual.median) out << *stats.residual.median;
    out << ',' << stats.residual.count << ',' << draw_ms << ',' << writer_ms << '\n';
}

}  // namespace

int main(int argc, char* argv[]) {
    const auto launched = Clock::now();
    try {
        const auto options = parse_options(argc, argv);
        if (fs::exists(options.destination)) {
            throw std::runtime_error("Output already exists: " + options.destination.string());
        }
        if (fs::weakly_canonical(options.left_cache) == fs::weakly_canonical(options.right_cache)) {
            throw std::runtime_error("Use separate left and right flow-window directories");
        }
        if (!options.metrics.empty() &&
            (fs::exists(options.metrics / "native_frames.csv") ||
             fs::exists(options.metrics / "native_render_summary.csv") ||
             fs::weakly_canonical(options.destination) == fs::weakly_canonical(options.metrics / "native_frames.csv"))) {
            throw std::runtime_error("Renderer metrics already exist or alias the output");
        }
        // Preserve legacy precision unless a caller set it explicitly.
        if (setenv(tf32_setting, "0", 0) != 0) {
            throw std::runtime_error("Cannot configure MLX TF32");
        }
        mx::set_default_device(options.cache_only ? mx::Device::cpu : mx::Device::gpu);

        const auto load_start = Clock::now();
        Camera left{"left", "LEFT", options.left, options.left_cache};
        Camera right{"right", "RIGHT", options.right, options.right_cache};
        for (auto* camera : {&left, &right}) {
            camera->cache_key = options.cache_key.empty()
                ? file_identity(camera->recording) + "|" + file_identity(options.weights) +
                      "|tf32=" + std::getenv(tf32_setting)
                : options.cache_key;
        }
        const auto [left_first, left_last] = left.reader.bounds();
        const auto [right_first, right_last] = right.reader.bounds();
        if (std::min(left_first, right_first) < 0) {
            throw std::runtime_error("Expected nonnegative TUM-VIE timestamps");
        }
        Time start = options.left_only ? left_first : std::min(left_first, right_first);
        Time stop = (options.left_only ? left_last : std::max(left_last, right_last)) + 1;
        const Time first_eligible = std::max(left_first, right_first) + history_us + bin_us;
        const Time last_eligible = std::min(left_last, right_last) - future_us - bin_us;
        if (first_eligible > last_eligible) {
            throw std::runtime_error("No complete stereo prediction windows");
        }
        Time first_ref = ((first_eligible + stride_us - 1) / stride_us) * stride_us;
        Time last_ref = (last_eligible / stride_us) * stride_us;
        const auto schedule = options.schedule.empty() ? std::vector<Window>{}
                                                       : bflow::read_schedule(options.schedule);
        if (!schedule.empty()) {
            if (schedule.front().reference < first_ref || schedule.back().reference > last_ref) {
                throw std::runtime_error("Schedule lies outside complete stereo prediction windows");
            }
            first_ref = schedule.front().reference;
            last_ref = schedule.back().reference;
            if (options.clip_to_schedule) {
                start = first_ref;
                stop = last_ref + future_us;
            }
        }
        if (first_ref > last_ref) {
            throw std::runtime_error("No complete windows on the reference grid");
        }
        const Time total = (last_ref - first_ref) / stride_us + 1;

        std::unique_ptr<bflow::BFlowNet> model;
        if (options.cache_only) {
            for (const auto* camera : {&left, &right}) {
                for (Time ref = first_ref; ref <= last_ref; ref += stride_us) {
                    const auto path = bflow::prediction_path(camera->windows, ref);
                    if (!fs::is_regular_file(path) ||
                        (options.compact_samples && !fs::is_regular_file(bflow::samples_path(path)))) {
                        throw std::runtime_error("Incomplete cached render at " + path.string());
                    }
                }
            }
        } else {
            fs::create_directories(left.windows);
            fs::create_directories(right.windows);
            model = std::make_unique<bflow::BFlowNet>(options.weights.string());
        }
        const double load_ms = elapsed_ms(load_start);

        if (options.destination.has_parent_path()) {
            fs::create_directories(options.destination.parent_path());
        }
        auto temporary_video = options.destination;
        temporary_video.replace_extension(".partial.mp4");
        if (fs::exists(temporary_video)) {
            throw std::runtime_error("Partial video already exists: " + temporary_video.string());
        }

        std::ofstream frame_csv;
        if (!options.metrics.empty()) {
            fs::create_directories(options.metrics);
            frame_csv.open(options.metrics / "native_frames.csv");
            if (!frame_csv) throw std::runtime_error("Cannot write frame metrics");
            frame_csv << "frame,camera,mode,slice_start_us,slice_end_us_exclusive,replay_us,"
                         "reference_us,offset_us,prediction_number,frame_start_idx,frame_end_idx_exclusive,"
                         "frame_events,bflow_start_idx,bflow_end_idx_exclusive,bflow_input_events,"
                         "reference_points,visible_points,mean_event_support,residual_median_px,"
                         "residual_n,draw_frame_ms,writer_submit_frame_ms\n";
        }

        const auto render_start = Clock::now();
        const cv::Size size = options.left_only ? cv::Size{width, height}
                                               : cv::Size{video_width, panel_height};
        cv::VideoWriter writer(temporary_video.string(), codec, fps, size);
        if (!writer.isOpened()) {
            throw std::runtime_error("OpenCV could not open the MP4 writer");
        }
        std::cout << "Render mode: " << (options.debug ? "debug" : "default") << '\n';
        std::optional<Time> active_ref;
        std::size_t frames = 0;
        double event_read_ms = 0, prediction_prepare_ms = 0, draw_ms_total = 0, writer_ms_total = 0;

        for (Time block = start; block < stop; block += read_block_us) {
            const Time block_end = std::min(block + read_block_us, stop);
            const auto event_read_start = Clock::now();
            left.read_block(block, block_end);
            right.read_block(block, block_end);
            event_read_ms += elapsed_ms(event_read_start);

            for (Time t = block; t < block_end; t += frame_us) {
                const Time end = std::min(t + frame_us, block_end);
                const Time mid = t + (end - t) / 2;
                std::optional<Time> ref;
                Time number = 0;

                if (mid >= first_ref && mid < last_ref + future_us) {
                    ref = std::min(last_ref, (mid / stride_us) * stride_us);
                    number = (*ref - first_ref) / stride_us + 1;
                    if (active_ref != ref) {
                        const auto prepare_start = Clock::now();
                        const auto* row = schedule.empty() ? nullptr : &schedule.at(number - 1);
                        prepare_window(left, *ref, model.get(), options,
                                       row ? std::optional{row->left} : std::nullopt);
                        prepare_window(right, *ref, model.get(), options,
                                       row ? std::optional{row->right} : std::nullopt);
                        prediction_prepare_ms += elapsed_ms(prepare_start);
                        active_ref = ref;
                    }
                }

                const auto draw_start = Clock::now();
                cv::Mat frame(size, CV_8UC3, black);
                auto left_hud_area = frame.colRange(0, panel_width);
                auto right_hud_area = frame.colRange(panel_width, video_width);
                auto left_sensor = options.left_only ? frame : left_hud_area;
                auto right_sensor = options.left_only ? cv::Mat{} : right_hud_area;

                const auto left_stats = draw_panel(left_sensor, left, t, end, mid, ref, options);
                const auto right_stats = draw_panel(right_sensor, right, t, end, mid, ref, options);
                const auto left_hud = hud_lines(left, left_stats, t, end, mid, ref, number, total, options);
                const auto right_hud = hud_lines(right, right_stats, t, end, mid, ref, number, total, options);
                draw_hud(left_hud_area, left_hud, options.debug);
                draw_hud(right_hud_area, right_hud, options.debug);

                const double draw_ms = elapsed_ms(draw_start);
                if (options.debug) {
                    hud_line(left_hud_area, "Render " + decimal(draw_ms, 2) + " ms/frame",
                             static_cast<int>(left_hud.size()) + 1);
                }

                const auto writer_start = Clock::now();
                writer.write(frame);
                const double writer_ms = elapsed_ms(writer_start);
                draw_ms_total += draw_ms;
                writer_ms_total += writer_ms;
                if (frame_csv.is_open()) {
                    frame_row(frame_csv, frames, t, end, mid, ref, number, left,
                              left_stats, options.debug, draw_ms, writer_ms);
                    frame_row(frame_csv, frames, t, end, mid, ref, number, right,
                              right_stats, options.debug, draw_ms, writer_ms);
                }
                ++frames;
            }
        }

        const auto finalize_start = Clock::now();
        writer.release();
        if (!fs::is_regular_file(temporary_video) || fs::file_size(temporary_video) == 0) {
            throw std::runtime_error("Video writer produced no output");
        }
        fs::rename(temporary_video, options.destination);
        const double finalize_ms = elapsed_ms(finalize_start);
        const double render_ms = elapsed_ms(render_start);
        if (frame_csv.is_open()) {
            frame_csv.flush();
            std::ofstream summary(options.metrics / "native_render_summary.csv");
            summary << "replay_start_us,replay_end_us_exclusive,frames,width,height,playback_fps,"
                       "load_ms,event_read_ms,prediction_prepare_ms,draw_ms,writer_submit_ms,"
                       "finalize_ms,render_ms,process_ms\n"
                    << start << ',' << stop << ',' << frames << ',' << size.width << ','
                    << size.height << ',' << fps << ',' << load_ms << ',' << event_read_ms
                    << ',' << prediction_prepare_ms << ',' << draw_ms_total << ','
                    << writer_ms_total << ',' << finalize_ms << ',' << render_ms << ','
                    << elapsed_ms(launched) << '\n';
            summary.flush();
            if (!frame_csv || !summary) throw std::runtime_error("Could not save render measurements");
        }
        std::cout << "Stereo HDF5 block reads: " << event_read_ms << " ms\n";
        std::cout << "Stereo prediction preparation: " << prediction_prepare_ms << " ms\n";
        std::cout << "Saved " << frames << " frames to " << options.destination << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "stereo-flow: " << error.what() << '\n';
        return 1;
    }
}
