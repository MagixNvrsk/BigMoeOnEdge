#include "draft_memory_telemetry.h"

#include <string>
#include <utility>

namespace bmoe::detail {
namespace {

std::string device_label(ggml_backend_dev_t device, bool host) {
    if (host) return "CPU";
    if (!device) return "unknown";

    const char * name = ggml_backend_dev_name(device);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
    const char * backend = reg ? ggml_backend_reg_name(reg) : "backend";
    // The process-wide registry index is unique even if two devices or backends expose the same
    // human-readable name. device_id is useful context, but ggml explicitly allows it to be NULL.
    size_t index = 0;
    while (index < ggml_backend_dev_count() && ggml_backend_dev_get(index) != device) ++index;
    std::string label = std::string(name ? name : "device") + " [" + backend + " #" +
                        (index < ggml_backend_dev_count() ? std::to_string(index) : "unregistered") + "]";
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(device, &props);
    if (props.device_id && props.device_id[0] != '\0') label += " (" + std::string(props.device_id) + ")";
    return label;
}

} // namespace

void add_draft_context_memory(const DraftBufferSizes & sequence_memory,
                              const DraftBufferSizes & scheduler_compute_capacity,
                              DraftMemoryTelemetry & telemetry) {
    for (const auto & [buft, bytes] : sequence_memory) {
        telemetry.add(buft, bytes, DraftMemoryComponent::KvState);
    }
    for (const auto & [buft, bytes] : scheduler_compute_capacity) {
        telemetry.add(buft, bytes, DraftMemoryComponent::Compute);
    }
}

void DraftMemoryTelemetry::add(ggml_backend_buffer_type_t buft, size_t bytes,
                               DraftMemoryComponent component, DraftMemoryInputKind input_kind) {
    if (bytes == 0) return;

    DeviceKey key;
    if (buft) {
        // Some backends expose pinned/host memory through a buffer type associated with a
        // device (for example, the model output device's host buffer type). It is still host
        // memory, not device VRAM, so classify every host buffer in the CPU ledger.
        key.host = ggml_backend_buft_is_host(buft);
        key.device = key.host ? nullptr : ggml_backend_buft_get_device(buft);
    }

    Bytes & entry = by_device_[key];
    switch (component) {
        case DraftMemoryComponent::KvState: entry.kv_state += bytes; break;
        case DraftMemoryComponent::Compute: entry.compute += bytes; break;
        case DraftMemoryComponent::Input:
            entry.input += bytes;
            entry.dedicated_input = entry.dedicated_input || input_kind == DraftMemoryInputKind::DedicatedBuffer;
            entry.host_rows_input = entry.host_rows_input || input_kind == DraftMemoryInputKind::HostRows;
            break;
    }
}

DraftMemoryMeasurement DraftMemoryTelemetry::finish() const {
    DraftMemoryMeasurement result;
    for (const auto & [key, bytes] : by_device_) {
        DraftMemoryDevice item;
        item.device = device_label(key.device, key.host);
        item.kv_state_bytes = bytes.kv_state;
        item.compute_bytes = bytes.compute;
        item.input_bytes = bytes.input;
        item.kv_state_available = bytes.kv_state > 0;
        item.compute_available = bytes.compute > 0;
        item.input_available = bytes.input > 0 && (bytes.dedicated_input || bytes.host_rows_input);
        result.available = result.available || item.kv_state_available || item.compute_available || item.input_available;
        result.input_available = result.input_available || item.input_available;
        item.input_kind = bytes.dedicated_input && bytes.host_rows_input ? "mixed"
                        : bytes.dedicated_input ? "dedicated_buffer"
                        : bytes.host_rows_input ? "host_rows" : "unavailable";
        result.devices.push_back(std::move(item));
    }
    return result;
}

} // namespace bmoe::detail
