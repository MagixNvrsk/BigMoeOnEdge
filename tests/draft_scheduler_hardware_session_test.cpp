// Opt-in, model-backed Draft scheduler telemetry test. Unlike the backend buffer probe, this
// opens the real target + DFlash models through Session::open(), generates tokens, and reads the
// production llama_context scheduler snapshots. It requires two explicitly selected physical GPUs.
//
// Usage:
//   BMOE_RUN_DRAFT_HARDWARE_TESTS=1
//   BMOE_DRAFT_GPU_DEVICE_0=<ggml device name>
//   BMOE_DRAFT_GPU_DEVICE_1=<ggml device name>
//   bmoe_draft_scheduler_hardware_session_test <target.gguf> <drafter.gguf>
#include "bmoe/session.h"

#include "ggml-backend.h"

#include <cstdio>
#include <memory>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int skip(const std::string & reason) {
    std::printf("SKIP: %s\n", reason.c_str());
    return 77;
}

int fail(const std::string & reason) {
    std::fprintf(stderr, "FAIL: %s\n", reason.c_str());
    return 1;
}

} // namespace

int main(int argc, char ** argv) {
    const char * opt_in = std::getenv("BMOE_RUN_DRAFT_HARDWARE_TESTS");
    if (!opt_in || std::string(opt_in) != "1")
        return skip("set BMOE_RUN_DRAFT_HARDWARE_TESTS=1 to enable the physical-GPU session test");
    if (argc != 3)
        return fail("usage: <target.gguf> <drafter.gguf>");

    const char * name0 = std::getenv("BMOE_DRAFT_GPU_DEVICE_0");
    const char * name1 = std::getenv("BMOE_DRAFT_GPU_DEVICE_1");
    if (!name0 || !*name0 || !name1 || !*name1)
        return skip("set BMOE_DRAFT_GPU_DEVICE_0 and BMOE_DRAFT_GPU_DEVICE_1 to two ggml GPU device names");
    if (std::string(name0) == name1)
        return fail("the two selected GPU device names must differ");

    ggml_backend_load_all();
    ggml_backend_dev_t devices[2] = {
        ggml_backend_dev_by_name(name0),
        ggml_backend_dev_by_name(name1),
    };
    std::string ids[2];
    for (int i = 0; i < 2; ++i) {
        if (!devices[i]) return skip(std::string("backend device not present: ") + (i == 0 ? name0 : name1));
        const auto type = ggml_backend_dev_type(devices[i]);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU)
            return fail(std::string("selected device is not a GPU/IGPU: ") + ggml_backend_dev_name(devices[i]));
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(devices[i], &props);
        if (!props.device_id || !*props.device_id)
            return skip(std::string("device has no stable physical identifier: ") + ggml_backend_dev_name(devices[i]));
        ids[i] = props.device_id;
    }
    if (ids[0] == ids[1])
        return fail("the selected backend names resolve to the same physical device_id");

    bmoe::SessionConfig cfg;
    cfg.model_path = argv[1];
    cfg.n_threads = 2;
    cfg.n_ctx = 256;
    cfg.n_batch = 128;
    cfg.n_ubatch = 64;
    cfg.n_gpu_layers = -1; // let llama.cpp distribute all target layers across the selected devices
    cfg.device_use = bmoe::DeviceUse::All;
    cfg.device_list = {name0, name1};
    cfg.spec.source = bmoe::DraftSource::drafter;
    cfg.spec.drafter_file = argv[2];
    cfg.spec.drafter_on_devices = true;
    cfg.spec.draft_max = 3;

    std::string error;
    std::unique_ptr<bmoe::Session> session = bmoe::Session::open(cfg, error);
    if (!session) return fail("real target/Draft session failed to open: " + error);

    bmoe::GenerateRequest request;
    request.prompt = "The quick brown fox";
    request.n_predict = 24;
    request.clear_kv = true;
    const bmoe::RunResult run = session->generate(request);
    if (!run) return fail("real target/Draft generation failed: " + run.error);
    if (run.summary.mtp_drafted <= 0)
        return fail("the real Draft driver did not produce any draft tokens");

    const bmoe::DraftMemoryMeasurement memory = session->draft_memory();
    if (memory.scheduler_compute_source != "allocated_buffers")
        return fail("expected allocator-backed scheduler measurements, got source=" +
                    memory.scheduler_compute_source);

    for (int i = 0; i < 2; ++i) {
        bool found = false;
        for (const bmoe::DraftMemoryDevice & row : memory.devices) {
            if (row.device.find(ids[i]) != std::string::npos &&
                row.scheduler_compute_available &&
                (row.compute_bytes > 0 || row.kv_state_bytes > 0)) {
                found = true;
                std::printf("DEVICE: %s KV=%llu compute=%llu scheduler_peak=%llu capacity_changes=%llu\n",
                            row.device.c_str(),
                            static_cast<unsigned long long>(row.kv_state_bytes),
                            static_cast<unsigned long long>(row.compute_bytes),
                            static_cast<unsigned long long>(row.scheduler_compute_peak_bytes),
                            static_cast<unsigned long long>(row.scheduler_capacity_changes));
                break;
            }
        }
        if (!found)
            return fail(std::string("the live Draft context exposed no allocator-backed scheduler/KV data for ")
                        + (i == 0 ? name0 : name1) + " (" + ids[i] + ")");
    }

    std::printf("PASS: real Draft session generated %d tokens; drafted=%d accepted=%d; "
                "scheduler reallocations same_size=%llu changed_size=%llu\n",
                run.summary.n_generated, run.summary.mtp_drafted, run.summary.mtp_accepted,
                static_cast<unsigned long long>(memory.scheduler_reallocations_same_size),
                static_cast<unsigned long long>(memory.scheduler_reallocations_changed_size));
    return 0;
}
