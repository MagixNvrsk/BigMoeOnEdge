#include "draft_memory_telemetry.h"

#include <algorithm>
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

DraftSchedulerHistory DraftSchedulerCapacityTracker::observe(const DraftBufferSizes & current,
                                                                        uint64_t reallocations_same_size,
                                                                        uint64_t reallocations_changed_size) {
    std::map<DraftSchedulerDeviceKey, size_t, DraftSchedulerDeviceKeyLess> snapshot_by_device;
    for (const auto & [buft, bytes] : current) {
        auto & entry = history_.buffers[buft];
        entry.current = bytes;
        entry.peak = std::max(entry.peak, bytes);
        const auto previous = previous_.find(buft);
        if (previous != previous_.end()) {
            if (previous->second != bytes) ++entry.capacity_changes;
        } else if (has_snapshot_ && bytes != 0) {
            // A buffer type first appearing after the baseline is a 0 -> capacity transition.
            ++entry.capacity_changes;
        }

        DraftSchedulerDeviceKey key;
        if (buft) {
            key.host = ggml_backend_buft_is_host(buft);
            key.device = key.host ? nullptr : ggml_backend_buft_get_device(buft);
        }
        snapshot_by_device[key] += bytes;
    }
    // A buffer type absent from a later snapshot has a current capacity of zero.
    for (const auto & [buft, previous_bytes] : previous_) {
        if (current.find(buft) == current.end()) {
            auto & entry = history_.buffers[buft];
            entry.current = 0;
            if (previous_bytes != 0) ++entry.capacity_changes;
        }
    }
    for (const auto & [key, bytes] : snapshot_by_device) {
        auto & peak = device_peak_[key];
        peak = std::max(peak, bytes);
    }

    DraftBufferSizes next = current;
    for (const auto & [buft, bytes] : previous_)
        if (next.find(buft) == next.end()) next[buft] = 0;
    previous_ = std::move(next);
    has_snapshot_ = true;
    history_.device_peak = device_peak_;
    history_.reallocations_same_size = reallocations_same_size;
    history_.reallocations_changed_size = reallocations_changed_size;
    return history_;
}

void add_draft_model_memory(const DraftBufferSizes & model_memory, DraftMemoryTelemetry & telemetry) {
    uint64_t source_bytes = 0;
    for (const auto & [buft, bytes] : model_memory) {
        source_bytes += bytes;
        telemetry.add(buft, bytes, DraftMemoryComponent::ModelWeights);
    }
    telemetry.set_model_source_bytes(source_bytes);
}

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

void DraftMemoryTelemetry::add_scheduler_history(const DraftSchedulerHistory & history) {
    for (const auto & [buft, state] : history.buffers) {
        DeviceKey key;
        if (buft) {
            key.host = ggml_backend_buft_is_host(buft);
            key.device = key.host ? nullptr : ggml_backend_buft_get_device(buft);
        }
        Bytes & entry = by_device_[key];
        entry.scheduler_compute_observed = true;
        entry.scheduler_capacity_changes += state.capacity_changes;
    }
    for (const auto & [key, peak] : history.device_peak) {
        DeviceKey device_key{key.device, key.host};
        by_device_[device_key].scheduler_peak = peak;
    }
    scheduler_reallocations_same_size_ = history.reallocations_same_size;
    scheduler_reallocations_changed_size_ = history.reallocations_changed_size;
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
        case DraftMemoryComponent::ModelWeights: entry.model += bytes; break;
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
    result.available = scheduler_reallocations_same_size_ > 0 || scheduler_reallocations_changed_size_ > 0;
    result.scheduler_reallocations_same_size = scheduler_reallocations_same_size_;
    result.scheduler_reallocations_changed_size = scheduler_reallocations_changed_size_;
    result.model_source_bytes = model_source_bytes_;
    for (const auto & [key, bytes] : by_device_) {
        result.model_total_bytes += bytes.model;
        if (!key.host && !key.device) result.model_unclassified_bytes += bytes.model;
    }
    result.model_bytes_consistent = result.model_source_bytes == result.model_total_bytes;
    for (const auto & [key, bytes] : by_device_) {
        DraftMemoryDevice item;
        item.device = device_label(key.device, key.host);
        item.model_bytes = bytes.model;
        item.kv_state_bytes = bytes.kv_state;
        item.compute_bytes = bytes.compute;
        item.scheduler_compute_peak_bytes = bytes.scheduler_peak;
        item.scheduler_capacity_changes = bytes.scheduler_capacity_changes;
        item.scheduler_capacity_changed = bytes.scheduler_capacity_changes > 0;
        item.input_bytes = bytes.input;
        item.model_available = bytes.model > 0;
        item.kv_state_available = bytes.kv_state > 0;
        item.compute_available = bytes.compute > 0;
        item.scheduler_compute_available = bytes.scheduler_compute_observed;
        item.input_available = bytes.input > 0 && (bytes.dedicated_input || bytes.host_rows_input);
        result.available = result.available || item.model_available || item.kv_state_available || item.compute_available || item.input_available ||
                           item.scheduler_compute_available || item.scheduler_capacity_changed ||
                           result.scheduler_reallocations_same_size > 0 || result.scheduler_reallocations_changed_size > 0;
        result.input_available = result.input_available || item.input_available;
        item.input_kind = bytes.dedicated_input && bytes.host_rows_input ? "mixed"
                        : bytes.dedicated_input ? "dedicated_buffer"
                        : bytes.host_rows_input ? "host_rows" : "unavailable";
        result.devices.push_back(std::move(item));
    }
    return result;
}

} // namespace bmoe::detail
