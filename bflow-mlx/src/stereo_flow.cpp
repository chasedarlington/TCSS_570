#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <hdf5.h>
#include <mlx/mlx.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "bflow/bflow_net.hpp"
#include "bflow/config.hpp"
#include "bflow/voxelizer.hpp"

namespace fs = std::filesystem;
namespace mx = mlx::core;
using Time = std::int64_t;
using Clock = std::chrono::steady_clock;

namespace settings {
constexpr int required_paths = 6;
constexpr std::string_view debug_flag = "--debug";
constexpr std::string_view sensor = "Prophesee Gen4 CD";
constexpr char timestamp_dataset[] = "/events/t";
constexpr char offset_dataset[] = "/t_offset";
constexpr char tensor_key[] = "control_points";
constexpr char tf32_setting[] = "MLX_ENABLE_TF32";
constexpr char flow_prefix[] = "flow-";
constexpr char flow_extension[] = ".safetensors";
constexpr char partial_extension[] = ".partial.safetensors";
constexpr int filename_digits = 8;

constexpr int width = 1280;
constexpr int height = 720;
constexpr int scale = 2;
constexpr int panel_width = width / scale;
constexpr int panel_height = height / scale;
constexpr int video_width = 2 * panel_width;
constexpr int fps = 25;
constexpr Time us_per_second = 1'000'000;
constexpr double us_per_ms = 1'000.0;
constexpr Time frame_us = us_per_second / fps;
constexpr Time read_block_us = us_per_second;
constexpr Time stride_us = 250'000;
constexpr Time residual_slice_us = 10'000;
constexpr Time bin_us = 12'500;
constexpr int iterations = 12;
constexpr int bins = bflow::BFlowConfig::input_bins;
constexpr Time history_us =
    (bflow::BFlowConfig::correlation_bins - 1) * bin_us;
constexpr Time future_us =
    (bflow::BFlowConfig::context_bins - 1) * bin_us;

constexpr int sample_start = 30;
constexpr int sample_stride = 60;
constexpr int text_x = 8;
constexpr int text_y = 15;
constexpr int text_spacing = 16;
constexpr int hud_padding = 5;
constexpr double font_scale = 0.41;
constexpr int line_width = 1;
constexpr int tip_radius = 2;
constexpr int reference_dot_radius = 3;
constexpr int degree = bflow::BFlowConfig::bezier_degree;
constexpr int channels = bflow::BFlowConfig::control_channels;
constexpr std::array<int, 11> bernstein{
    1, 10, 45, 120, 210, 252, 210, 120, 45, 10, 1
};
constexpr auto polarity = bflow::PolarityEncoding::tum_vie;

constexpr int distance_type_l2 = 2;  // OpenCV's Euclidean distance selector.
const cv::Scalar black{0, 0, 0};
const cv::Scalar white{255, 255, 255};
const cv::Scalar yellow{78, 211, 255};             // BGR
const cv::Scalar reference_color{255, 200, 80};    // BGR
const cv::Vec3b positive_event{255, 0, 0};
const cv::Vec3b negative_event{0, 0, 255};
const int codec = cv::VideoWriter::fourcc('m', 'p', '4', 'v');

static_assert(degree + 1 == bernstein.size());
static_assert(channels == 2 * degree);
static_assert(us_per_second % fps == 0);
}  // namespace settings

namespace {
using namespace settings;

using IndexRange = std::pair<hsize_t, hsize_t>;
using Controls = std::array<float, channels>;
using Hud = std::vector<std::string>;

template <herr_t (*Close)(hid_t)>
class H5Handle {
public:
    explicit H5Handle(hid_t id) : id_(id) {
        if (id_ < 0) {
            throw std::runtime_error("Cannot open HDF5 object");
        }
    }

    ~H5Handle() { Close(id_); }
    H5Handle(const H5Handle&) = delete;
    H5Handle& operator=(const H5Handle&) = delete;

    hid_t get() const { return id_; }

private:
    hid_t id_;
};

class TimestampReader {
public:
    explicit TimestampReader(const fs::path& path)
        : file_(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)),
          dataset_(H5Dopen2(file_.get(), timestamp_dataset, H5P_DEFAULT)),
          space_(H5Dget_space(dataset_.get())),
          memory_(H5Screate_simple(1, &one_, nullptr)) {
        if (H5Lexists(file_.get(), offset_dataset, H5P_DEFAULT) != 0) {
            throw std::runtime_error("Expected shared-clock TUM-VIE timestamps");
        }
        if (H5Sget_simple_extent_ndims(space_.get()) != 1 ||
            H5Sget_simple_extent_dims(space_.get(), &size_, nullptr) < 0 ||
            size_ == 0) {
            throw std::runtime_error("Invalid timestamp dataset: " + path.string());
        }
    }

    Time first() const { return at(0); }
    Time last() const { return at(size_ - 1); }

    hsize_t lower_bound(Time target) const {
        hsize_t lo = 0;
        hsize_t hi = size_;
        while (lo < hi) {
            const auto mid = lo + (hi - lo) / 2;
            if (at(mid) < target) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    IndexRange range(Time start, Time stop) const {
        return {lower_bound(start), lower_bound(stop)};
    }

private:
    Time at(hsize_t index) const {
        Time result{};
        if (H5Sselect_hyperslab(space_.get(), H5S_SELECT_SET, &index, nullptr,
                                &one_, nullptr) < 0 ||
            H5Dread(dataset_.get(), H5T_NATIVE_INT64, memory_.get(), space_.get(),
                    H5P_DEFAULT, &result) < 0) {
            throw std::runtime_error("Cannot read timestamps. Check HDF5_PLUGIN_PATH.");
        }
        return result;
    }

    static constexpr hsize_t one_ = 1;
    H5Handle<H5Fclose> file_;
    H5Handle<H5Dclose> dataset_;
    H5Handle<H5Sclose> space_;
    H5Handle<H5Sclose> memory_;
    hsize_t size_{};
};

struct Camera {
    std::string_view label;
    fs::path recording;
    fs::path windows;
    TimestampReader timestamps;
    bflow::EventSoA events;
    hsize_t block_first_index{};
    std::size_t cursor{};
    IndexRange input_indices{};
    std::vector<Controls> controls;

    Camera(std::string_view name, fs::path input, fs::path cache)
        : label(name), recording(std::move(input)), windows(std::move(cache)),
          timestamps(recording) {}

    void read_block(Time start, Time stop) {
        block_first_index += events.size();
        events = bflow::read_events_hdf5(recording, start, stop, polarity);
        cursor = 0;
    }
};

std::string decimal(double value, int precision) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << value;
    return out.str();
}

std::string seconds(Time time) {
    return decimal(static_cast<double>(time) / us_per_second, 3);
}

std::string index_range(hsize_t start, hsize_t stop) {
    return "[" + std::to_string(start) + ", " + std::to_string(stop) + ")";
}

fs::path prediction_path(const Camera& camera, Time ref) {
    std::ostringstream name;
    name << flow_prefix << std::setw(filename_digits) << std::setfill('0')
         << ref << flow_extension;
    return camera.windows / name.str();
}

void prepare_window(Camera& camera, Time ref,
                    const bflow::BFlowNet& model, bool debug) {
    const Time first_center = ref - history_us;
    const Time last_center = ref + future_us;
    const auto [start, stop] =
        bflow::extended_time_window(first_center, last_center, bins);

    if (debug) {
        camera.input_indices = camera.timestamps.range(start, stop);
    }

    const auto path = prediction_path(camera, ref);
    auto prediction = [&]() -> mx::array {
        if (fs::exists(path)) {
            return mx::load_safetensors(path.string()).first.at(tensor_key);
        }

        const auto events =
            bflow::read_events_hdf5(camera.recording, start, stop, polarity);
        const auto voxels =
            bflow::voxelize(events, width, height, bins, first_center, last_center);
        const auto input =
            mx::array(voxels.begin(), {1, height, width, bins}, mx::float32);
        auto result = model.forward(input, iterations);
        mx::eval(result);

        auto temporary = path;
        temporary.replace_extension(partial_extension);
        mx::save_safetensors(temporary.string(), {{tensor_key, result}});
        fs::rename(temporary, path);
        return result;
    }();

    if (prediction.shape() != mx::Shape{1, height, width, channels} ||
        prediction.dtype() != mx::float32) {
        throw std::runtime_error("Unexpected flow tensor in " + path.string());
    }

    prediction = mx::contiguous(prediction);
    mx::eval(prediction);
    const float* data = prediction.data<float>();

    camera.controls.clear();
    for (int y = sample_start; y < height; y += sample_stride) {
        for (int x = sample_start; x < width; x += sample_stride) {
            Controls controls{};
            std::copy_n(data + (y * width + x) * channels, channels, controls.begin());
            if (!std::all_of(controls.begin(), controls.end(),
                             [](float value) { return std::isfinite(value); })) {
                throw std::runtime_error("Nonfinite sampled controls in " + path.string());
            }
            camera.controls.push_back(controls);
        }
    }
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

cv::Point panel_position(const cv::Point2d& point) {
    return {cvRound(point.x / scale), cvRound(point.y / scale)};
}

bool inside_sensor(int x, int y) {
    return x >= 0 && x < width && y >= 0 && y < height;
}

std::string nearest_event_residual(const Camera& camera, Time ref,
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
        for (int y = sample_start; y < height; y += sample_stride) {
            for (int x = sample_start; x < width; x += sample_stride) {
                const auto point =
                    sensor_position(x, y, camera.controls[point_index++], coefficients);
                if (point.x >= 0 && point.x <= width - 1 &&
                    point.y >= 0 && point.y <= height - 1) {
                    distances.push_back(
                        distance_map.at<float>(cvRound(point.y), cvRound(point.x)));
                }
            }
        }
    }

    if (distances.empty()) {
        return "n/a (n=0)";
    }

    auto middle = distances.begin() + distances.size() / 2;
    std::nth_element(distances.begin(), middle, distances.end());
    double median = *middle;
    if (distances.size() % 2 == 0) {
        median = (median + *std::max_element(distances.begin(), middle)) / 2;
    }
    return decimal(median, 2) + " px (median, n=" +
           std::to_string(distances.size()) + ")";
}

Hud draw_panel(cv::Mat panel, Camera& camera, Time start, Time stop, Time mid,
               std::optional<Time> ref, Time number, Time total, bool debug) {
    const auto first = camera.cursor;
    const auto& events = camera.events;
    while (camera.cursor < events.size() && events.t_us[camera.cursor] < stop) {
        const auto i = camera.cursor++;
        const int x = static_cast<int>(events.x[i]);
        const int y = static_cast<int>(events.y[i]);
        if (inside_sensor(x, y)) {
            panel.at<cv::Vec3b>(y / scale, x / scale) =
                events.polarity[i] > 0 ? positive_event : negative_event;
        }
    }

    Hud lines{std::string(camera.label) + " | " + std::string(sensor) +
              " | clock " + seconds(mid) + " s"};

    if (ref) {
        const double tau = static_cast<double>(mid - *ref) / future_us;
        const auto current = basis(tau);
        const auto previous =
            basis(std::max(0.0, tau - static_cast<double>(frame_us) / future_us));
        std::size_t i = 0;
        for (int y = sample_start; y < height; y += sample_stride) {
            for (int x = sample_start; x < width; x += sample_stride) {
                const auto& controls = camera.controls[i++];
                const auto tail = panel_position(sensor_position(x, y, controls, previous));
                const auto tip = panel_position(sensor_position(x, y, controls, current));
                cv::line(panel, tail, tip, yellow, line_width, cv::LINE_AA);
                cv::circle(panel, {x / scale, y / scale}, reference_dot_radius,
                           reference_color, cv::FILLED, cv::LINE_AA);
                cv::circle(panel, tip, tip_radius, yellow, cv::FILLED, cv::LINE_AA);
            }
        }

        lines.push_back("Ref " + seconds(*ref) + " s | offset " +
                        decimal(static_cast<double>(mid - *ref) / us_per_ms, 1) +
                        " ms | prediction " + std::to_string(number) +
                        " of " + std::to_string(total));
    } else {
        lines.push_back("Events only | reference and prediction n/a");
    }

    if (debug) {
        lines.push_back("Event integration [" + seconds(start) + ", " + seconds(stop) +
                        ") s | frame stride " + decimal(frame_us / us_per_ms, 1) +
                        " ms | ref stride " + decimal(stride_us / us_per_ms, 1) + " ms");

        const auto [input_first, input_end] = camera.input_indices;
        lines.push_back("Frame events " + std::to_string(camera.cursor - first) +
                        " | BFlow input events " +
                        (ref ? std::to_string(input_end - input_first) : "n/a") +
                        " | reference points " +
                        std::to_string(ref ? camera.controls.size() : 0));

        lines.push_back("Frame source indices " +
                        index_range(camera.block_first_index + first,
                                    camera.block_first_index + camera.cursor));
        lines.push_back("BFlow source indices " +
                        (ref ? index_range(input_first, input_end) : "n/a"));
        lines.push_back("Nearest-event residual " +
                        (ref ? nearest_event_residual(camera, *ref, start, stop,
                                                      first, camera.cursor)
                             : "n/a (n=0)"));
    }

    return lines;
}

void draw_hud(cv::Mat panel, const Hud& lines, bool reserve_timing_row) {
    const int rows = static_cast<int>(lines.size()) + reserve_timing_row;
    const int bottom = text_y + (rows - 1) * text_spacing + hud_padding;
    panel.rowRange(0, bottom).setTo(black);
    for (std::size_t i = 0; i < lines.size(); ++i) {
        cv::putText(panel, lines[i], {text_x, text_y + static_cast<int>(i) * text_spacing},
                    cv::FONT_HERSHEY_SIMPLEX, font_scale, white, line_width, cv::LINE_AA);
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    const bool debug = argc == required_paths + 2 &&
                       std::string_view{argv[required_paths + 1]} == debug_flag;
    if (argc != required_paths + 1 && !debug) {
        std::cerr << "Usage: " << argv[0]
                  << " LEFT.h5 RIGHT.h5 WEIGHTS.safetensors"
                  << " LEFT_WINDOWS RIGHT_WINDOWS OUTPUT.mp4 [--debug]\n";
        return 2;
    }

    try {
        const fs::path weights{argv[3]};
        const fs::path destination{argv[6]};
        if (fs::exists(destination)) {
            throw std::runtime_error("Output already exists: " + destination.string());
        }
        if (fs::weakly_canonical(argv[4]) == fs::weakly_canonical(argv[5])) {
            throw std::runtime_error("Use separate left and right flow-window directories");
        }
        if (setenv(tf32_setting, "0", 1) != 0) {
            throw std::runtime_error("Cannot disable MLX TF32");
        }
        mx::set_default_device(mx::Device::gpu);

        Camera left{"LEFT", argv[1], argv[4]};
        Camera right{"RIGHT", argv[2], argv[5]};
        const Time left_first = left.timestamps.first();
        const Time right_first = right.timestamps.first();
        const Time left_last = left.timestamps.last();
        const Time right_last = right.timestamps.last();

        const Time start = std::min(left_first, right_first);
        const Time stop = std::max(left_last, right_last) + 1;
        const Time first_eligible =
            std::max(left_first, right_first) + history_us + bin_us;
        const Time last_eligible =
            std::min(left_last, right_last) - future_us - bin_us;
        if (first_eligible > last_eligible) {
            throw std::runtime_error("No complete stereo prediction windows");
        }
        const Time first_ref = ((first_eligible + stride_us - 1) / stride_us) * stride_us;
        const Time last_ref = (last_eligible / stride_us) * stride_us;
        if (first_ref > last_ref) {
            throw std::runtime_error("No complete stereo windows on the reference grid");
        }
        const Time total = (last_ref - first_ref) / stride_us + 1;

        if (destination.has_parent_path()) {
            fs::create_directories(destination.parent_path());
        }
        fs::create_directories(left.windows);
        fs::create_directories(right.windows);

        const bflow::BFlowNet model{weights.string()};
        cv::VideoWriter writer(destination.string(), codec, fps, {video_width, panel_height});
        if (!writer.isOpened()) {
            throw std::runtime_error("OpenCV could not open the MP4 writer");
        }

        std::cout << "Render mode: " << (debug ? "debug" : "default") << '\n';
        std::optional<Time> active_ref;
        std::size_t frames = 0;
        
        double event_read_ms = 0.0;
        for (Time block = start; block < stop; block += read_block_us) {
            const Time block_end = std::min(block + read_block_us, stop);
            
            const auto event_read_start = Clock::now();
            left.read_block(block, block_end);
            right.read_block(block, block_end);
            event_read_ms +=
                std::chrono::duration<double, std::milli>(
                    Clock::now() - event_read_start).count();

            for (Time t = block; t < block_end; t += frame_us) {
                const Time end = std::min(t + frame_us, block_end);
                const Time mid = t + (end - t) / 2;
                std::optional<Time> ref;
                Time number = 0;

                if (mid >= first_ref && mid < last_ref + future_us) {
                    ref = std::min(last_ref, (mid / stride_us) * stride_us);
                    number = (*ref - first_ref) / stride_us + 1;
                    if (active_ref != ref) {
                        std::cout << "Preparing stereo prediction " << number
                                  << " of " << total << " at " << *ref << " us\n";
                        prepare_window(left, *ref, model, debug);
                        prepare_window(right, *ref, model, debug);
                        active_ref = ref;
                    }
                }

                const auto render_begin = Clock::now();
                cv::Mat frame(panel_height, video_width, CV_8UC3, black);
                auto left_panel = frame.colRange(0, panel_width);
                auto right_panel = frame.colRange(panel_width, video_width);

                const auto left_hud =
                    draw_panel(left_panel, left, t, end, mid, ref, number, total, debug);
                const auto right_hud =
                    draw_panel(right_panel, right, t, end, mid, ref, number, total, debug);
                draw_hud(left_panel, left_hud, debug);
                draw_hud(right_panel, right_hud, debug);

                if (debug) {
                    const double elapsed_ms =
                        std::chrono::duration<double, std::milli>(Clock::now() - render_begin)
                            .count();
                    cv::putText(left_panel,
                                "Stereo render " + decimal(elapsed_ms, 2) + " ms/frame",
                                {text_x, text_y + static_cast<int>(left_hud.size()) * text_spacing},
                                cv::FONT_HERSHEY_SIMPLEX, font_scale, white,
                                line_width, cv::LINE_AA);
                }

                writer.write(frame);
                ++frames;
            }
        }

        writer.release();
        std::cout << "Stereo HDF5 block reads: " << event_read_ms << " ms\n";
        std::cout << "Saved " << frames << " frames to " << destination << '\n';
    } catch (const std::exception& error) {
        std::cerr << "stereo-flow: " << error.what() << '\n';
        return 1;
    }
}