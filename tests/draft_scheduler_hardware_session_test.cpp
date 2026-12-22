// Opt-in, model-backed Draft scheduler telemetry test. This opens a real target + DFlash
// session on two explicitly selected physical GPUs, then reuses that same Draft context for
// progressively wider prefill graphs. Unlike the backend smoke probe, it checks actual
// llama_context scheduler buffers and context-owned Draft KV allocations.
//
// Usage:
//   BMOE_RUN_DRAFT_HARDWARE_TESTS=1
//   BMOE_DRAFT_GPU_DEVICE_0=<ggml device name>
//   BMOE_DRAFT_GPU_DEVICE_1=<ggml device name>
//   bmoe_draft_scheduler_hardware_session_test <target.gguf> <drafter.gguf>
#include "bmoe/session.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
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
    if (argc != 3) return fail("usage: <target.gguf> <drafter.gguf>");

    const char * name0 = std::getenv("BMOE_DRAFT_GPU_DEVICE_0");
    const char * name1 = std::getenv("BMOE_DRAFT_GPU_DEVICE_1");
    if (!name0 || !*name0 || !name1 || !*name1)
        return skip("set BMOE_DRAFT_GPU_DEVICE_0 and BMOE_DRAFT_GPU_DEVICE_1 to two ggml GPU device names");
    if (std::string(name0) == name1) return fail("the two selected GPU device names must differ");

    ggml_backend_load_all();
    ggml_backend_dev_t devices[2] = {ggml_backend_dev_by_name(name0), ggml_backend_dev_by_name(name1)};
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
    if (ids[0] == ids[1]) return fail("the selected backend names resolve to the same physical device_id");

    bmoe::SessionConfig cfg;
    cfg.model_path = argv[1];
    cfg.n_threads = 2;
    cfg.n_ctx = 256;
    cfg.n_batch = 128;
    cfg.n_ubatch = 128;
    cfg.n_gpu_layers = -1;
    cfg.device_use = bmoe::DeviceUse::All;
    cfg.device_list = {name0, name1};
    cfg.spec.source = bmoe::DraftSource::drafter;
    cfg.spec.drafter_file = argv[2];
    cfg.spec.drafter_on_devices = true;
    cfg.spec.draft_max = 3;

    std::string error;
    std::unique_ptr<bmoe::Session> session = bmoe::Session::open(cfg, error);
    if (!session) return fail("real target/Draft session failed to open: " + error);

    // Different prompt lengths create distinct prefill graph widths without replacing the
    // context. Clear only sequence state; the Draft context and its scheduler remain alive.
    std::vector<std::string> prompts = {"graph width probe"};
    for (const size_t words : {8u, 32u, 96u}) {
        std::string prompt = "graph width probe";
        for (size_t i = 0; i < words; ++i) prompt += " reservation";
        prompts.push_back(std::move(prompt));
    }
    std::vector<size_t> graph_widths;
    for (const auto & prompt : prompts) {
        const auto tokens = session->tokenize(prompt, false, false);
        if (tokens.empty() || tokens.size() > static_cast<size_t>(cfg.n_ubatch))
            return fail("test prompt did not produce a non-empty graph width within n_ubatch");
        graph_widths.push_back(tokens.size());
    }
    if (!std::is_sorted(graph_widths.begin(), graph_widths.end()) ||
        std::adjacent_find(graph_widths.begin(), graph_widths.end()) != graph_widths.end())
        return fail("test prompts must tokenize to strictly increasing graph widths");

    bool saw_capacity_change = false;
    uint64_t previous_same_reallocs = 0;
    uint64_t previous_changed_reallocs = 0;
    std::map<std::string, uint64_t> previous_capacity_changes;
    for (size_t step = 0; step < prompts.size(); ++step) {
        bmoe::GenerateRequest request;
        request.prompt = prompts[step];
        request.n_predict = 12;
        request.clear_kv = true;
        const bmoe::RunResult run = session->generate(request);
        if (!run) return fail("Draft generation failed at graph width " +
                              std::to_string(graph_widths[step]) + ": " + run.error);
        if (run.summary.mtp_drafted <= 0)
            return fail("the real Draft driver produced no draft tokens at graph width " +
                        std::to_string(graph_widths[step]));

        const bmoe::DraftMemoryMeasurement memory = session->draft_memory();
        if (memory.scheduler_compute_source != "allocated_buffers")
            return fail("expected allocator-backed scheduler measurements, got source=" +
                        memory.scheduler_compute_source);

        // llama_model::memory_breakdown() is grouped by backend buffer type. Production
        // telemetry classifies host/pinned-host buffers as CPU and device-local buffers by owner.
        // Compute shares against all reported model allocations, not KV or scheduler bytes.
        if (!memory.model_bytes_consistent ||
            memory.model_source_bytes != memory.model_total_bytes)
            return fail("Draft model source bytes do not reconcile with per-device telemetry");
        if (memory.model_unclassified_bytes != 0)
            return fail("Draft model has " + std::to_string(memory.model_unclassified_bytes) +
                        " bytes on unclassified backend buffer types");
        uint64_t model_total_bytes = 0;
        uint64_t selected_gpu_model_bytes = 0;
        uint64_t host_model_bytes = 0;
        uint64_t other_model_bytes = 0;
        for (const bmoe::DraftMemoryDevice & row : memory.devices) {
            if (!row.model_available) continue;
            model_total_bytes += row.model_bytes;
            if (row.device == "CPU") {
                host_model_bytes += row.model_bytes;
            } else if (row.device.find(ids[0]) != std::string::npos ||
                       row.device.find(ids[1]) != std::string::npos) {
                selected_gpu_model_bytes += row.model_bytes;
            } else {
                other_model_bytes += row.model_bytes;
            }
        }
        if (model_total_bytes != memory.model_source_bytes)
            return fail("sum of per-device model rows differs from the source model memory breakdown");
        if (model_total_bytes == 0 || selected_gpu_model_bytes == 0)
            return fail("Draft model memory breakdown contains no model-weight allocation on the selected GPUs");

        for (int device_index = 0; device_index < 2; ++device_index) {
            bool found = false;
            for (const bmoe::DraftMemoryDevice & row : memory.devices) {
                if (row.device.find(ids[device_index]) == std::string::npos) continue;
                // Both selected devices must own real model buffers and Draft KV/state.
                // Do not impose an arbitrary percentage or an even split: report the measured share.
                if (row.model_bytes == 0 || !row.model_available || row.kv_state_bytes == 0 ||
                    !row.kv_state_available || !row.scheduler_compute_available)
                    return fail(std::string("Draft model weights, KV, or scheduler telemetry are missing on GPU ") +
                                (device_index == 0 ? name0 : name1));
                found = true;
                const uint64_t old_changes = previous_capacity_changes[row.device];
                if (row.scheduler_capacity_changes > old_changes) saw_capacity_change = true;
                previous_capacity_changes[row.device] = row.scheduler_capacity_changes;
                const double share_all = 100.0 * static_cast<double>(row.model_bytes) /
                                         static_cast<double>(model_total_bytes);
                const double share_gpu = 100.0 * static_cast<double>(row.model_bytes) /
                                         static_cast<double>(selected_gpu_model_bytes);
                std::printf("GRAPH: width=%zu device=%s model_weights=%llu model_share_all=%.2f%% "
                            "model_share_selected_gpus=%.2f%% KV=%llu scheduler_current=%llu "
                            "scheduler_peak=%llu capacity_changes=%llu\n",
                            graph_widths[step], row.device.c_str(),
                            static_cast<unsigned long long>(row.model_bytes), share_all, share_gpu,
                            static_cast<unsigned long long>(row.kv_state_bytes),
                            static_cast<unsigned long long>(row.compute_bytes),
                            static_cast<unsigned long long>(row.scheduler_compute_peak_bytes),
                            static_cast<unsigned long long>(row.scheduler_capacity_changes));
                break;
            }
            if (!found)
                return fail(std::string("no Draft-context telemetry row for GPU ") +
                            (device_index == 0 ? name0 : name1) + " (" + ids[device_index] + ")");
        }
        std::printf("MODEL_PLACEMENT: source=%llu aggregated=%llu unclassified=%llu "
                    "selected_gpu_local=%llu host_cpu_or_pinned=%llu other=%llu bytes\n",
                    static_cast<unsigned long long>(memory.model_source_bytes),
                    static_cast<unsigned long long>(memory.model_total_bytes),
                    static_cast<unsigned long long>(memory.model_unclassified_bytes),
                    static_cast<unsigned long long>(selected_gpu_model_bytes),
                    static_cast<unsigned long long>(selected_gpu_model_bytes),
                    static_cast<unsigned long long>(host_model_bytes),
                    static_cast<unsigned long long>(other_model_bytes));

        if (memory.scheduler_reallocations_same_size > previous_same_reallocs ||
            memory.scheduler_reallocations_changed_size > previous_changed_reallocs)
            saw_capacity_change = true;
        previous_same_reallocs = memory.scheduler_reallocations_same_size;
        previous_changed_reallocs = memory.scheduler_reallocations_changed_size;
        std::printf("STEP: width=%zu generated=%d drafted=%d accepted=%d "
                    "realloc_same=%llu realloc_changed=%llu\n",
                    graph_widths[step], run.summary.n_generated, run.summary.mtp_drafted,
                    run.summary.mtp_accepted,
                    static_cast<unsigned long long>(memory.scheduler_reallocations_same_size),
                    static_cast<unsigned long long>(memory.scheduler_reallocations_changed_size));
    }

    if (!saw_capacity_change)
        return fail("graph widths varied on one live Draft context, but no real scheduler capacity "
                    "transition or realloc counter change was observed; inspect the backend's "
                    "reservation behavior rather than treating unchanged buffers as a resize");

    std::puts("PASS: the Draft context retained placement on both physical GPUs and its real "
              "scheduler buffers changed across repeated, progressively wider graph reservations");
    return 0;
}
