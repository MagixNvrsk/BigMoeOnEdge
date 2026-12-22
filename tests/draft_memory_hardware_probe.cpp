#include "draft_memory_telemetry.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr size_t kProbeBytes = 4096;

struct DeviceProbe {
    ggml_backend_dev_t device = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::string name;
    std::string device_id;
};

void fail(const std::string & message) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
}

void release(std::vector<DeviceProbe> & probes) {
    for (auto & probe : probes) {
        if (probe.buffer) ggml_backend_buffer_free(probe.buffer);
        if (probe.backend) ggml_backend_free(probe.backend);
    }
}

} // namespace

int main() {
    const char * opt_in = std::getenv("BMOE_RUN_DRAFT_HARDWARE_TESTS");
    if (!opt_in || std::string(opt_in) != "1") {
        std::puts("SKIP: set BMOE_RUN_DRAFT_HARDWARE_TESTS=1 on a host with two physical GPU devices");
        return 77;
    }

    // Load the same dynamically shipped backend modules that the application discovers beside
    // its executable. This process starts with no synthetic backend registrations.
    ggml_backend_load_all();

    std::vector<DeviceProbe> devices;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        if (!device) continue;
        const auto type = ggml_backend_dev_type(device);
        // ACCEL includes CPU-side BLAS/AMX-style devices; META may wrap multiple devices.
        // Require a stable physical ID so the same GPU exposed by two backend modules is not
        // mistaken for two independent accelerators.
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(device, &props);
        if (!props.device_id || props.device_id[0] == '\0') continue;
        const std::string device_id = props.device_id;
        const bool duplicate = std::any_of(devices.begin(), devices.end(), [&](const auto & known) {
            return known.device_id == device_id;
        });
        if (duplicate) continue;
        DeviceProbe candidate;
        candidate.device = device;
        const char * name = ggml_backend_dev_name(device);
        candidate.name = name ? name : "unnamed GPU";
        candidate.device_id = device_id;
        devices.push_back(std::move(candidate));
    }
    if (devices.size() < 2) {
        std::printf("SKIP: found %zu uniquely identified physical GPU/IGPU device(s); two are required\\n",
                    devices.size());
        return 77;
    }

    std::vector<DeviceProbe> probes;
    bmoe::detail::DraftMemoryTelemetry telemetry;
    for (size_t i = 0; i < 2; ++i) {
        DeviceProbe probe;
        probe.device = devices[i].device;
        probe.name = devices[i].name;
        probe.device_id = devices[i].device_id;
        probe.backend = ggml_backend_dev_init(probe.device, nullptr);
        if (!probe.backend) {
            release(probes);
            fail("could not initialize physical backend device: " + probe.name);
            return 1;
        }

        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(probe.device);
        if (!buft) {
            probes.push_back(std::move(probe));
            release(probes);
            fail("physical backend exposes no default buffer type: " + probes.back().name);
            return 1;
        }
        probe.buffer = ggml_backend_buft_alloc_buffer(buft, kProbeBytes);
        if (!probe.buffer) {
            probes.push_back(std::move(probe));
            const std::string failed_name = probes.back().name;
            release(probes);
            fail("could not allocate a real backend buffer on: " + failed_name);
            return 1;
        }

        const size_t actual_bytes = ggml_backend_buffer_get_size(probe.buffer);
        if (actual_bytes < kProbeBytes) {
            probes.push_back(std::move(probe));
            const std::string failed_name = probes.back().name;
            release(probes);
            fail("backend returned a smaller-than-requested allocation on: " + failed_name);
            return 1;
        }
        telemetry.add(ggml_backend_buffer_get_type(probe.buffer), actual_bytes,
                      bmoe::detail::DraftMemoryComponent::Compute);
        std::printf("ALLOCATED: %s (%s) — %zu bytes\n", probe.name.c_str(), probe.device_id.c_str(), actual_bytes);
        probes.push_back(std::move(probe));
    }

    const auto measurement = telemetry.finish();
    bool ok = measurement.devices.size() == 2;
    if (!ok) std::fprintf(stderr, "FAIL: expected two distinct telemetry device rows, got %zu\n",
                          measurement.devices.size());
    std::vector<bool> matched(measurement.devices.size(), false);
    for (const auto & probe : probes) {
        bool found = false;
        for (size_t i = 0; i < measurement.devices.size(); ++i) {
            const auto & row = measurement.devices[i];
            if (!matched[i] && row.device.find(probe.name) != std::string::npos &&
                row.compute_bytes >= kProbeBytes && row.compute_available) {
                matched[i] = true;
                found = true;
                break;
            }
        }
        if (!found) {
            std::fprintf(stderr, "FAIL: telemetry did not attribute a distinct real buffer row to %s\n",
                         probe.name.c_str());
            ok = false;
        }
    }

    release(probes);
    if (!ok) return 1;
    std::puts("PASS: real GPU backend buffers remain attributed to two distinct devices");
    return 0;
}
