#include "draft_memory_telemetry.h"

#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

namespace {

ggml_backend_reg g_registry{};
ggml_backend_device g_devices[2]{};
ggml_backend_buffer_type g_buffer_types[5]{};

const char * registry_name(ggml_backend_reg_t) {
    return "telemetry-fixture";
}

size_t registry_device_count(ggml_backend_reg_t) {
    return 2;
}

ggml_backend_dev_t registry_device(ggml_backend_reg_t, size_t index) {
    return index < 2 ? &g_devices[index] : nullptr;
}

const char * device_name(ggml_backend_dev_t) {
    // Deliberately collide: display names must never be used as the grouping key.
    return "TEST-ACCEL";
}

const char * device_description(ggml_backend_dev_t) {
    return "Synthetic telemetry-only device";
}

void device_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    if (free) *free = 0;
    if (total) *total = 0;
}

ggml_backend_dev_type device_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

void device_props(ggml_backend_dev_t, ggml_backend_dev_props * props) {
    props->name = "TEST-ACCEL";
    props->description = "Synthetic telemetry-only device";
    props->memory_free = 0;
    props->memory_total = 0;
    props->type = GGML_BACKEND_DEVICE_TYPE_ACCEL;
    props->device_id = nullptr;
}

ggml_backend_buffer_type_t device_buffer_type(ggml_backend_dev_t device) {
    const auto index = static_cast<size_t>(reinterpret_cast<uintptr_t>(device->context));
    return index < 2 ? &g_buffer_types[index] : nullptr;
}

const char * buffer_type_name(ggml_backend_buffer_type_t buft) {
    const auto index = static_cast<size_t>(reinterpret_cast<uintptr_t>(buft->context));
    return index == 2 || index == 3 ? "TEST-HOST" : "TEST-ACCEL-BUFT";
}

size_t buffer_type_alignment(ggml_backend_buffer_type_t) {
    return 1;
}

bool buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    const auto index = static_cast<size_t>(reinterpret_cast<uintptr_t>(buft->context));
    return index == 2 || index == 3;
}

void initialize_fixture() {
    g_registry.api_version = GGML_BACKEND_API_VERSION;
    g_registry.iface.get_name = registry_name;
    g_registry.iface.get_device_count = registry_device_count;
    g_registry.iface.get_device = registry_device;

    for (size_t i = 0; i < 2; ++i) {
        g_buffer_types[i].iface.get_name = buffer_type_name;
        g_buffer_types[i].iface.get_alignment = buffer_type_alignment;
        g_buffer_types[i].iface.is_host = buffer_type_is_host;
        g_buffer_types[i].device = &g_devices[i];
        g_buffer_types[i].context = reinterpret_cast<void *>(static_cast<uintptr_t>(i));

        g_devices[i].iface.get_name = device_name;
        g_devices[i].iface.get_description = device_description;
        g_devices[i].iface.get_memory = device_memory;
        g_devices[i].iface.get_type = device_type;
        g_devices[i].iface.get_props = device_props;
        g_devices[i].iface.get_buffer_type = device_buffer_type;
        g_devices[i].reg = &g_registry;
        g_devices[i].context = reinterpret_cast<void *>(static_cast<uintptr_t>(i));
    }

    for (size_t i = 2; i < 4; ++i) {
        g_buffer_types[i].iface.get_name = buffer_type_name;
        g_buffer_types[i].iface.get_alignment = buffer_type_alignment;
        g_buffer_types[i].iface.is_host = buffer_type_is_host;
        g_buffer_types[i].device = i == 3 ? &g_devices[0] : nullptr;
        g_buffer_types[i].context = reinterpret_cast<void *>(static_cast<uintptr_t>(i));
    }
    // A second distinct buffer type owned by device 0 lets the fixture catch the invalid
    // sum-of-independent-type-peaks (48 + 64) versus peak-of-device-snapshot (96).
    g_buffer_types[4].iface.get_name = buffer_type_name;
    g_buffer_types[4].iface.get_alignment = buffer_type_alignment;
    g_buffer_types[4].iface.is_host = buffer_type_is_host;
    g_buffer_types[4].device = &g_devices[0];
    g_buffer_types[4].context = reinterpret_cast<void *>(static_cast<uintptr_t>(4));

    ggml_backend_register(&g_registry);
}

bool check(bool condition, const char * message) {
    if (!condition) std::fprintf(stderr, "FAIL: %s\n", message);
    return condition;
}

} // namespace

int main() {
    initialize_fixture();

    bool ok = true;
    ggml_backend_buffer_i buffer_iface{};
    ggml_backend_buffer_t first = ggml_backend_buffer_init(&g_buffer_types[0], buffer_iface, nullptr, 128);
    ggml_backend_buffer_t second = ggml_backend_buffer_init(&g_buffer_types[1], buffer_iface, nullptr, 256);
    ggml_backend_buffer_t host = ggml_backend_buffer_init(&g_buffer_types[2], buffer_iface, nullptr, 4);
    ggml_backend_buffer_t device_host = ggml_backend_buffer_init(&g_buffer_types[3], buffer_iface, nullptr, 16);

    bmoe::detail::DraftMemoryTelemetry telemetry;
    telemetry.add(ggml_backend_buffer_get_type(first), ggml_backend_buffer_get_size(first),
                  bmoe::detail::DraftMemoryComponent::KvState);
    telemetry.add(ggml_backend_buffer_get_type(first), 32, bmoe::detail::DraftMemoryComponent::Compute);
    telemetry.add(ggml_backend_buffer_get_type(first), 16, bmoe::detail::DraftMemoryComponent::Input,
                  bmoe::detail::DraftMemoryInputKind::DedicatedBuffer);

    telemetry.add(ggml_backend_buffer_get_type(second), ggml_backend_buffer_get_size(second),
                  bmoe::detail::DraftMemoryComponent::KvState);
    telemetry.add(ggml_backend_buffer_get_type(second), 64, bmoe::detail::DraftMemoryComponent::Compute);
    telemetry.add(ggml_backend_buffer_get_type(second), 8, bmoe::detail::DraftMemoryComponent::Input,
                  bmoe::detail::DraftMemoryInputKind::HostRows);

    telemetry.add(ggml_backend_buffer_get_type(host), ggml_backend_buffer_get_size(host),
                  bmoe::detail::DraftMemoryComponent::KvState);
    telemetry.add(ggml_backend_buffer_get_type(device_host), 8, bmoe::detail::DraftMemoryComponent::Input,
                  bmoe::detail::DraftMemoryInputKind::HostRows);
    telemetry.add(nullptr, 0, bmoe::detail::DraftMemoryComponent::Compute);

    // Exercise the same source-to-component adapter used by the live context probe:
    // sequence memory becomes KV/state, while only scheduler.compute becomes compute.
    bmoe::detail::DraftMemoryTelemetry context_components;
    const bmoe::detail::DraftBufferSizes sequence_memory{
        {&g_buffer_types[0], 128},
        {&g_buffer_types[1], 256},
    };
    // llama_context::memory_breakdown() coalesces scheduler sizes by buffer type.
    // Simulate two scheduler backends sharing each buffer type: their contributions must be
    // summed once into that type's owning device row, not exposed as duplicate device rows.
    bmoe::detail::DraftBufferSizes scheduler_compute;
    scheduler_compute[&g_buffer_types[0]] += 20;
    scheduler_compute[&g_buffer_types[0]] += 12;
    scheduler_compute[&g_buffer_types[1]] += 40;
    scheduler_compute[&g_buffer_types[1]] += 24;
    const bmoe::detail::DraftBufferSizes model_memory{
        {&g_buffer_types[0], 1024},
        {&g_buffer_types[1], 2048},
    };
    bmoe::detail::add_draft_model_memory(model_memory, context_components);
    bmoe::detail::add_draft_context_memory(sequence_memory, scheduler_compute, context_components);
    bmoe::detail::DraftMemoryTelemetry unclassified_model;
    bmoe::detail::add_draft_model_memory(
        {{&g_buffer_types[0], 100}, {nullptr, 25}}, unclassified_model);
    bmoe::detail::DraftSchedulerCapacityTracker scheduler_tracker;
    bmoe::detail::DraftBufferSizes scheduler_snapshot = scheduler_compute;
    scheduler_snapshot[&g_buffer_types[4]] = 64; // same owning device as buffer type 0
    const auto first_history = scheduler_tracker.observe(scheduler_snapshot, 0, 0);
    ok &= check(first_history.buffers.at(&g_buffer_types[0]).current == 32 &&
                first_history.buffers.at(&g_buffer_types[0]).peak == 32 &&
                first_history.buffers.at(&g_buffer_types[0]).capacity_changes == 0,
                "the first scheduler observation establishes a baseline without counting a resize");

    bmoe::detail::DraftBufferSizes resized_scheduler = scheduler_snapshot;
    resized_scheduler[&g_buffer_types[0]] = 48;
    resized_scheduler[&g_buffer_types[4]] = 8;
    const auto resized_history = scheduler_tracker.observe(resized_scheduler, 0, 0);
    ok &= check(resized_history.buffers.at(&g_buffer_types[0]).current == 48 &&
                resized_history.buffers.at(&g_buffer_types[0]).peak == 48 &&
                resized_history.buffers.at(&g_buffer_types[0]).capacity_changes == 1 &&
                resized_history.reallocations_same_size == 0,
                "a capacity transition is recorded independently of the scheduler reallocation counter");

    const auto same_size_reallocated_history = scheduler_tracker.observe(resized_scheduler, 1, 0);
    ok &= check(same_size_reallocated_history.buffers.at(&g_buffer_types[0]).capacity_changes == 1 &&
                same_size_reallocated_history.reallocations_same_size == 1,
                "a same-size graph reallocation is visible even when buffer capacities do not change");

    const auto reused_history = scheduler_tracker.observe(resized_scheduler, 1, 0);
    ok &= check(reused_history.buffers.at(&g_buffer_types[0]).capacity_changes == 1 &&
                reused_history.reallocations_same_size == 1,
                "reusing unchanged scheduler capacities does not invent a resize or realloc");

    bmoe::detail::DraftBufferSizes added_buffer_type = resized_scheduler;
    added_buffer_type[&g_buffer_types[2]] = 12; // host buffer type first appears after the baseline
    const auto added_type_history = scheduler_tracker.observe(added_buffer_type, 1, 0);
    ok &= check(added_type_history.buffers.at(&g_buffer_types[2]).current == 12 &&
                added_type_history.buffers.at(&g_buffer_types[2]).capacity_changes == 1,
                "a newly appearing buffer type after the baseline is counted as a 0-to-capacity transition");

    bmoe::detail::DraftBufferSizes shrunk_scheduler;
    shrunk_scheduler[&g_buffer_types[0]] = 16;
    const auto shrunk_history = scheduler_tracker.observe(shrunk_scheduler, 1, 1);
    ok &= check(shrunk_history.buffers.at(&g_buffer_types[0]).current == 16 &&
                shrunk_history.buffers.at(&g_buffer_types[0]).peak == 48 &&
                shrunk_history.buffers.at(&g_buffer_types[0]).capacity_changes == 2 &&
                shrunk_history.buffers.at(&g_buffer_types[1]).current == 0 &&
                shrunk_history.buffers.at(&g_buffer_types[1]).capacity_changes == 1 &&
                shrunk_history.buffers.at(&g_buffer_types[2]).current == 0 &&
                shrunk_history.buffers.at(&g_buffer_types[2]).capacity_changes == 2 &&
                shrunk_history.reallocations_same_size == 1 &&
                shrunk_history.reallocations_changed_size == 1,
                "shrink, disappearance and both upstream realloc counters remain distinct");

    bmoe::detail::DraftBufferSizes reappeared_scheduler;
    reappeared_scheduler[&g_buffer_types[0]] = 16;
    reappeared_scheduler[&g_buffer_types[1]] = 24; // a previously disappeared type returns
    const auto reappeared_history = scheduler_tracker.observe(reappeared_scheduler, 1, 1);
    ok &= check(reappeared_history.buffers.at(&g_buffer_types[0]).capacity_changes == 2 &&
                reappeared_history.buffers.at(&g_buffer_types[1]).current == 24 &&
                reappeared_history.buffers.at(&g_buffer_types[1]).capacity_changes == 2 &&
                reappeared_history.buffers.at(&g_buffer_types[2]).current == 0 &&
                reappeared_history.buffers.at(&g_buffer_types[2]).capacity_changes == 2,
                "a disappeared buffer type returning is counted as a new 0-to-capacity transition");

    const auto empty_history = scheduler_tracker.observe({}, 1, 1);
    const auto still_empty_history = scheduler_tracker.observe({}, 1, 1);
    ok &= check(empty_history.buffers.at(&g_buffer_types[0]).current == 0 &&
                empty_history.buffers.at(&g_buffer_types[0]).capacity_changes == 3 &&
                still_empty_history.buffers.at(&g_buffer_types[0]).capacity_changes == 3 &&
                still_empty_history.buffers.at(&g_buffer_types[1]).capacity_changes == 2 &&
                still_empty_history.reallocations_same_size == 1 &&
                still_empty_history.reallocations_changed_size == 1,
                "repeated absence counts one capacity transition, not one per sampled graph");

    scheduler_tracker.reset(); // a new accepted Draft context starts a new counter/capacity epoch
    bmoe::detail::DraftBufferSizes next_context_snapshot;
    next_context_snapshot[&g_buffer_types[1]] = 7;
    const auto next_context_history = scheduler_tracker.observe(next_context_snapshot, 0, 0);
    ok &= check(next_context_history.buffers.size() == 1 &&
                next_context_history.buffers.at(&g_buffer_types[1]).current == 7 &&
                next_context_history.buffers.at(&g_buffer_types[1]).peak == 7 &&
                next_context_history.buffers.at(&g_buffer_types[1]).capacity_changes == 0 &&
                next_context_history.reallocations_same_size == 0 &&
                next_context_history.reallocations_changed_size == 0,
                "reset isolates a replacement Draft context's baseline, peak and lifetime realloc counters");

    bmoe::detail::DraftMemoryTelemetry history_telemetry;
    history_telemetry.add(&g_buffer_types[0], 16, bmoe::detail::DraftMemoryComponent::Compute);
    history_telemetry.add_scheduler_history(shrunk_history);
    const auto history_result = history_telemetry.finish();
    const auto history_device0 = std::find_if(history_result.devices.begin(), history_result.devices.end(),
        [](const auto & row) { return row.device.rfind("TEST-ACCEL [telemetry-fixture #", 0) == 0 &&
                                     row.scheduler_compute_peak_bytes == 96; });
    ok &= check(history_device0 != history_result.devices.end() &&
                history_device0->compute_bytes == 16 &&
                history_device0->scheduler_capacity_changes == 4 &&
                history_device0->scheduler_capacity_changed,
                "device peak is the maximum sum from one snapshot, not the sum of per-type peaks");
    const auto history_device1 = std::find_if(history_result.devices.begin(), history_result.devices.end(),
        [](const auto & row) { return row.device.rfind("TEST-ACCEL [telemetry-fixture #", 0) == 0 &&
                                     row.scheduler_compute_peak_bytes == 64; });
    ok &= check(history_device1 != history_result.devices.end() &&
                history_device1->scheduler_compute_available && history_device1->compute_bytes == 0,
                "a disappeared scheduler buffer reports a measured current capacity of zero");
    ok &= check(history_result.scheduler_reallocations_same_size == 1 &&
                history_result.scheduler_reallocations_changed_size == 1,
                "measurement exposes actual same-size and changed-size scheduler reallocations");

    const auto context_result = context_components.finish();
    ok &= check(context_result.model_source_bytes == 3072 &&
                context_result.model_total_bytes == 3072 &&
                context_result.model_unclassified_bytes == 0 &&
                context_result.model_bytes_consistent,
                "source model bytes reconcile exactly with the two-device aggregation");
    const auto unclassified_result = unclassified_model.finish();
    ok &= check(unclassified_result.model_source_bytes == 125 &&
                unclassified_result.model_total_bytes == 125 &&
                unclassified_result.model_unclassified_bytes == 25 &&
                unclassified_result.model_bytes_consistent &&
                unclassified_result.available && !unclassified_result.input_available &&
                std::find_if(unclassified_result.devices.begin(), unclassified_result.devices.end(),
                    [](const auto & row) { return row.device == "unknown" && row.model_bytes == 25 && row.model_available; }) !=
                    unclassified_result.devices.end(),
                "model-only telemetry remains available without implying input availability, and ownerless non-host buffers stay explicitly unclassified");
    ok &= check(context_result.devices.size() == 2,
                "context memory components retain separate backend device handles");
    for (const auto & row : context_result.devices) {
        const bool first_device = row.model_bytes == 1024 && row.model_available &&
                                  row.kv_state_bytes == 128 && row.compute_bytes == 32;
        const bool second_device = row.model_bytes == 2048 && row.model_available &&
                                   row.kv_state_bytes == 256 && row.compute_bytes == 64;
        ok &= check(first_device || second_device,
                    "model weights, sequence KV/state and scheduler compute remain separate per device");
    }

    const bmoe::DraftMemoryMeasurement result = telemetry.finish();
    ok &= check(ggml_backend_dev_count() >= 2, "both synthetic devices are registered with ggml");
    ok &= check(result.available && result.input_available, "measured components are available");
    ok &= check(result.devices.size() == 3, "two device handles and the host bucket remain separate");

    const auto find_device = [&](const std::string & prefix) {
        return std::find_if(result.devices.begin(), result.devices.end(), [&](const auto & item) {
            return item.device.rfind(prefix, 0) == 0;
        });
    };
    const auto first_row = find_device("TEST-ACCEL [telemetry-fixture #");
    const auto second_row = std::find_if(result.devices.begin(), result.devices.end(), [&](const auto & item) {
        return item.device.rfind("TEST-ACCEL [telemetry-fixture #", 0) == 0 && &item !=
               (first_row == result.devices.end() ? nullptr : &*first_row);
    });
    const auto host_row = find_device("CPU");

    ok &= check(first_row != result.devices.end(), "first same-named accelerator has a telemetry row");
    ok &= check(second_row != result.devices.end(), "second same-named accelerator has a separate telemetry row");
    ok &= check(host_row != result.devices.end(), "ownerless host buffer is attributed to CPU");
    if (first_row != result.devices.end() && second_row != result.devices.end()) {
        ok &= check(first_row->device != second_row->device, "same display names receive distinct registry-index labels");
        const bool dedicated_sizes = first_row->kv_state_bytes == 128 && first_row->compute_bytes == 32 &&
                                     first_row->input_bytes == 16 && first_row->input_kind == "dedicated_buffer";
        const bool host_rows_sizes = first_row->kv_state_bytes == 256 && first_row->compute_bytes == 64 &&
                                     first_row->input_bytes == 8 && first_row->input_kind == "host_rows";
        const bool other_dedicated_sizes = second_row->kv_state_bytes == 128 && second_row->compute_bytes == 32 &&
                                           second_row->input_bytes == 16 && second_row->input_kind == "dedicated_buffer";
        const bool other_host_rows_sizes = second_row->kv_state_bytes == 256 && second_row->compute_bytes == 64 &&
                                           second_row->input_bytes == 8 && second_row->input_kind == "host_rows";
        ok &= check(dedicated_sizes != host_rows_sizes && other_dedicated_sizes != other_host_rows_sizes &&
                    ((dedicated_sizes && other_host_rows_sizes) || (host_rows_sizes && other_dedicated_sizes)),
                    "the two handles retain distinct KV, compute, input sizes and input kinds");
    }
    if (host_row != result.devices.end()) {
        ok &= check(host_row->kv_state_bytes == 4 && host_row->kv_state_available,
                    "host allocation size and availability are preserved");
        ok &= check(host_row->input_bytes == 8 && host_row->input_available &&
                    host_row->input_kind == "host_rows",
                    "device-associated host rows are attributed to CPU, not device VRAM");
    }

    // A device may receive both a dedicated input allocation and host-row slices over
    // the lifetime represented by one measurement. Preserve both observations as "mixed".
    bmoe::detail::DraftMemoryTelemetry mixed_input;
    mixed_input.add(ggml_backend_buffer_get_type(first), 5,
                    bmoe::detail::DraftMemoryComponent::Input,
                    bmoe::detail::DraftMemoryInputKind::DedicatedBuffer);
    mixed_input.add(ggml_backend_buffer_get_type(first), 7,
                    bmoe::detail::DraftMemoryComponent::Input,
                    bmoe::detail::DraftMemoryInputKind::HostRows);
    mixed_input.add(ggml_backend_buffer_get_type(second), 0,
                    bmoe::detail::DraftMemoryComponent::KvState);
    const auto mixed_result = mixed_input.finish();
    ok &= check(mixed_result.devices.size() == 1,
                "zero-byte observations do not create a second device row");
    if (!mixed_result.devices.empty()) {
        const auto & mixed_row = mixed_result.devices.front();
        ok &= check(mixed_row.input_bytes == 12 && mixed_row.input_available &&
                    mixed_row.input_kind == "mixed",
                    "dedicated and host-row input observations combine as mixed");
        ok &= check(mixed_row.kv_state_bytes == 0 && !mixed_row.kv_state_available &&
                    mixed_row.compute_bytes == 0 && !mixed_row.compute_available,
                    "unobserved KV and compute components remain unavailable");
    }
    ok &= check(mixed_result.available && mixed_result.input_available,
                "input-only measurements make the aggregate available");

    ggml_backend_buffer_free(first);
    ggml_backend_buffer_free(second);
    ggml_backend_buffer_free(host);
    ggml_backend_buffer_free(device_host);

    std::printf("%s\n", ok ? "all Draft telemetry backend checks passed" : "FAILED");
    return ok ? 0 : 1;
}
