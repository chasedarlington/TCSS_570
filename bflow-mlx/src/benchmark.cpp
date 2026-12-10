#include "bflow/bflow_net.hpp"
#include "bflow/config.hpp"
#include "bflow/flow_files.hpp"
#include "bflow/voxelizer.hpp"
#include "bflow/workload.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace {
namespace fs = std::filesystem;
namespace mx = mlx::core;
using Clock = std::chrono::steady_clock;
using Time = std::int64_t;
using Config = bflow::BFlowConfig;

constexpr auto memory_interval = std::chrono::milliseconds(50);
constexpr std::string_view baseline = "baseline";
constexpr std::string_view optimized = "optimized";

double ms(Clock::time_point start, Clock::time_point end = Clock::now()) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

using bflow::Window;
using bflow::integer;
using bflow::read_schedule;

class MemorySamples {
public:
    MemorySamples(const fs::path& file, Clock::time_point start)
        : out_(file), start_(start) {
        if (!out_) {
            throw std::runtime_error("Cannot write process memory samples");
        }
        out_ << "wall_ns,elapsed_ms,phase,camera,reference_us,"
                "process_footprint_bytes,process_rss_bytes\n";
        mark("baseline");
        worker_ = std::thread([this] {
            std::unique_lock lock(mutex_);
            while (!stop_.wait_for(lock, memory_interval, [this] { return stopped_; })) {
                sample();
            }
        });
    }

    ~MemorySamples() {
        {
            std::lock_guard lock(mutex_);
            stopped_ = true;
        }
        stop_.notify_one();
        worker_.join();
    }

    void mark(std::string_view phase, std::string_view camera = {}, Time reference = 0) {
        std::lock_guard lock(mutex_);
        phase_ = phase;
        camera_ = camera;
        reference_ = reference;
        sample();
    }

private:
    void sample() {
        const auto wall = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        out_ << wall << ',' << ms(start_) << ',' << phase_ << ',' << camera_
             << ',' << reference_ << ',';
#ifdef __APPLE__
        task_vm_info_data_t info{};
        mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO,
                      reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS &&
            count >= TASK_VM_INFO_REV1_COUNT) {
            out_ << info.phys_footprint << ',' << info.resident_size << '\n';
            return;
        }
#endif
        out_ << ",\n";
    }

    std::ofstream out_;
    Clock::time_point start_;
    std::mutex mutex_;
    std::condition_variable stop_;
    std::thread worker_;
    bool stopped_ = false;
    std::string_view phase_, camera_;
    Time reference_{};
};

struct Camera {
    const char* name;
    fs::path output;
    bflow::Hdf5EventReader reader;
    bflow::EventIndexRange previous{};
    bflow::EventSoA events;

    Camera(const char* name_, const fs::path& recording, fs::path output_)
        : name(name_), output(std::move(output_)), reader(recording) {}

    std::uint64_t read(bflow::EventIndexRange next, bool reuse) {
        if (reuse && next.first >= previous.first && next.first < previous.second &&
            next.second >= previous.second) {
            const auto drop = static_cast<std::ptrdiff_t>(next.first - previous.first);
            auto trim = [drop](auto& column) {
                column.erase(column.begin(), column.begin() + drop);
            };
            trim(events.x);
            trim(events.y);
            trim(events.t_us);
            trim(events.polarity);
            reader.append(events, {previous.second, next.second});
            const auto read_count = next.second - previous.second;
            previous = next;
            return read_count;
        }

        events = reader.read(next);
        previous = next;
        return next.second - next.first;
    }

    void clear_window() {
        events = {};
        previous = {};
    }
};

void run_window(Camera& camera, const Window& window, bflow::EventIndexRange range,
                const bflow::BFlowNet& model, bool optimize, bool instrument,
                std::string_view cache_key, MemorySamples& memory, std::ostream* csv) {
    const auto first_center = window.reference - Config::history_us;
    const auto last_center = window.reference + Config::future_us;
    memory.mark("hdf5", camera.name, window.reference);
    const auto read_start = Clock::now();
    const auto fetched = camera.read(range, optimize);
    if (camera.events.size() != 0 &&
        (camera.events.t_us.front() < window.start || camera.events.t_us.back() >= window.stop)) {
        throw std::runtime_error(std::string(camera.name) + " source indices exceed the frozen time window");
    }
    const auto read_end = Clock::now();
    memory.mark("voxelize", camera.name, window.reference);

    bflow::ForwardDiagnostics diagnostics{};
    double voxel_ms, forward_ms, evaluate_ms, save_ms = 0;
    {
        const auto voxel_start = Clock::now();
        const auto input = [&] {
            const auto voxels = bflow::voxelize(
                camera.events, Config::sensor_width, Config::sensor_height,
                Config::input_bins, first_center, last_center);
            return mx::array(voxels.begin(),
                {1, Config::sensor_height, Config::sensor_width, Config::input_bins},
                mx::float32);
        }();
        voxel_ms = ms(voxel_start);
        if (!optimize) {
            camera.clear_window();
        }

        memory.mark("forward", camera.name, window.reference);
        const auto forward_start = Clock::now();
        auto prediction = model.forward(input, Config::default_iterations, optimize,
                                        instrument ? &diagnostics : nullptr);
        forward_ms = ms(forward_start);
        memory.mark("evaluate", camera.name, window.reference);
        const auto evaluate_start = Clock::now();
        mx::eval(prediction);
        evaluate_ms = ms(evaluate_start);

        if (csv) {
            const auto path = bflow::prediction_path(camera.output, window.reference);
            if (fs::exists(path) || fs::exists(bflow::samples_path(path))) {
                throw std::runtime_error("Uncached benchmark refuses existing prediction " + path.string());
            }
            const bflow::Metadata metadata{
                {"model", std::string(Config::model_name)}, {"tensor_layout", "NHWC"},
                {"cache_key", std::string(cache_key)}, {"camera", camera.name},
                {"reference_us", std::to_string(window.reference)},
            };

            memory.mark("save", camera.name, window.reference);
            const auto save_start = Clock::now();
            bflow::save_tensor(path, bflow::controls_key, prediction, metadata);
            if (optimize) {
                bflow::save_sample_controls(path, prediction, metadata);
            }
            save_ms = ms(save_start);
        }
        memory.mark("pre_cleanup", camera.name, window.reference);
    }
    memory.mark("cleanup", camera.name, window.reference);

    if (csv) {
        const double read_ms = ms(read_start, read_end);
        *csv << camera.name << ',' << window.number << ',' << window.reference << ','
             << window.start << ',' << window.stop << ',' << range.first << ','
             << range.second << ',' << range.second - range.first << ',' << fetched
             << ",uncached," << read_ms << ',' << voxel_ms << ',' << read_ms + voxel_ms
             << ',' << forward_ms << ',' << evaluate_ms << ',' << forward_ms + evaluate_ms
             << ',' << save_ms << ',' << instrument << ',';
        if (instrument) {
            *csv << diagnostics.feature_encoder_ms << ',' << diagnostics.correlation_pyramid_ms
                 << ',' << diagnostics.context_encoder_ms << ',' << diagnostics.bezier_recurrent_ms;
        } else {
            *csv << ",,,";
        }
        *csv << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) {
    const auto started = Clock::now();
    if (argc != 9 && argc != 10) {
        std::cerr << "Usage: bflow-batch LEFT RIGHT WEIGHTS SCHEDULE OUT "
                     "baseline|optimized CACHE_KEY WARMUP_PAIRS [--instrumented]\n";
        return 2;
    }
    try {
        const std::string_view mode = argv[6];
        const bool instrument = argc == 10;
        if ((mode != baseline && mode != optimized) ||
            (instrument && std::string_view(argv[9]) != "--instrumented")) {
            throw std::invalid_argument("Invalid batch mode");
        }
        const bool optimize = mode == optimized;
        const auto warmups = integer<std::size_t>(argv[8]);
        const auto schedule = read_schedule(argv[4]);
        const fs::path out = argv[5];
        // The runner allocates the parent. Each native pass owns its own directory.
        if (!fs::create_directory(out)) {
            throw std::runtime_error("Benchmark directory already exists: " + out.string());
        }
        for (const auto* camera : {"left", "right"}) {
            fs::create_directory(out / (std::string(camera) + "-windows"));
        }

        MemorySamples memory(out / "process_memory.csv", started);
        if (!mx::metal::is_available()) {
            throw std::runtime_error("MLX could not access an Apple Metal GPU");
        }
        mx::set_default_device(mx::Device::gpu);

        const auto load_start = Clock::now();
        memory.mark("load");
        Camera left("left", argv[1], out / "left-windows");
        Camera right("right", argv[2], out / "right-windows");
        const bflow::BFlowNet model(argv[3]);
        model.evaluate_weights();
        const double load_ms = ms(load_start);

        const auto run_pair = [&](const Window& window, std::ostream* csv) {
            run_window(left, window, window.left, model, optimize, instrument, argv[7], memory, csv);
            run_window(right, window, window.right, model, optimize, instrument, argv[7], memory, csv);
        };
        const auto warm_start = Clock::now();
        for (std::size_t index = 0; index < warmups; ++index) {
            run_pair(schedule[(schedule.size() / 2 + index) % schedule.size()], nullptr);
        }
        const double warmup_ms = ms(warm_start);
        // Do not carry over application-level event reuse from a warm-up source slice.
        left.clear_window();
        right.clear_window();

        std::ofstream csv(out / "native_windows.csv");
        if (!csv) {
            throw std::runtime_error("Cannot write native inference metrics");
        }
        csv << "camera,prediction_number,reference_us,input_start_us,input_end_us_exclusive,"
               "source_start_idx,source_end_idx_exclusive,input_events,hdf5_events_read,cache_status,"
               "hdf5_ms,voxelize_ms,prepare_ms,forward_ms,evaluate_ms,forward_and_evaluate_ms,"
               "save_ms,instrumented,feature_encoder_ms,correlation_pyramid_ms,"
               "context_encoder_ms,bezier_recurrent_ms\n";
        memory.mark("pre_batch");
        const auto batch_start = Clock::now();
        for (const auto& window : schedule) {
            std::cout << mode << " pair " << window.number << " at "
                      << window.reference << " us" << std::endl;
            run_pair(window, &csv);
            csv.flush();
        }
        const double batch_ms = ms(batch_start);
        left.clear_window();
        right.clear_window();
        memory.mark("post_batch");

        std::ofstream summary(out / "native_summary.csv");
        summary << "load_ms,warmup_pairs,warmup_ms,batch_ms,process_ms,stereo_pairs,instrumented\n"
                << load_ms << ',' << warmups << ',' << warmup_ms << ',' << batch_ms << ','
                << ms(started) << ',' << schedule.size() << ',' << instrument << '\n';
        summary.flush();
        if (!csv || !summary) {
            throw std::runtime_error("Could not save benchmark measurements");
        }
        std::cout << "Saved " << 2 * schedule.size() << " predictions to " << out << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "bflow-batch: " << error.what() << '\n';
        return 1;
    }
}
