#pragma once

// The buffer-ownership aggregation shared by the live Draft probe and its ggml backend fixture.
// Kept independent of llama_context so the test can feed it genuine registered backend buffers.

#include "bmoe/session.h"
#include "ggml-backend.h"

#include <functional>
#include <map>

namespace bmoe::detail {

enum class DraftMemoryComponent {
    ModelWeights,
    KvState,
    Compute,
    Input,
};

enum class DraftMemoryInputKind {
    None,
    DedicatedBuffer,
    HostRows,
};

using DraftBufferSizes = std::map<ggml_backend_buffer_type_t, size_t>;

struct DraftSchedulerBufferHistory {
    size_t current = 0;
    size_t peak = 0;
    uint64_t capacity_changes = 0;
};
struct DraftSchedulerDeviceKey {
    ggml_backend_dev_t device = nullptr;
    bool host = false;
};
struct DraftSchedulerDeviceKeyLess {
    bool operator()(const DraftSchedulerDeviceKey & a, const DraftSchedulerDeviceKey & b) const {
        if (a.host != b.host) return a.host < b.host;
        return std::less<ggml_backend_dev_t>{}(a.device, b.device);
    }
};
struct DraftSchedulerHistory {
    std::map<ggml_backend_buffer_type_t, DraftSchedulerBufferHistory> buffers;
    // Peak is the maximum sum for a device in one observed snapshot, not the sum of
    // independent per-buffer-type peaks from different moments.
    std::map<DraftSchedulerDeviceKey, size_t, DraftSchedulerDeviceKeyLess> device_peak;
    uint64_t reallocations_same_size = 0;
    uint64_t reallocations_changed_size = 0;
};

class DraftSchedulerCapacityTracker {
public:
    // A tracker belongs to exactly one accepted llama_context. Reset it when that context is replaced.
    void reset() {
        previous_.clear();
        history_ = {};
        has_snapshot_ = false;
        device_peak_.clear();
    }

    // Capacity snapshots detect size transitions; llama.cpp's separate perf counters detect graph reallocations.
    DraftSchedulerHistory observe(const DraftBufferSizes & current, uint64_t reallocations_same_size,
                                  uint64_t reallocations_changed_size);

private:
    DraftBufferSizes previous_;
    DraftSchedulerHistory history_;
    bool has_snapshot_ = false;
    std::map<DraftSchedulerDeviceKey, size_t, DraftSchedulerDeviceKeyLess> device_peak_;
};

class DraftMemoryTelemetry;

// Keep the source-to-component mapping in one testable place. Both maps are one current snapshot
// already aggregated by buffer type: sequence memory comes from llama_memory_i::memory_breakdown(),
// while scheduler compute contains only llama_context::memory_breakdown().compute. The capacity
// tracker separately observes successive snapshots; only its peak/change metadata is cumulative.
void add_draft_model_memory(const DraftBufferSizes & model_memory, DraftMemoryTelemetry & telemetry);
void add_draft_context_memory(const DraftBufferSizes & sequence_memory,
                              const DraftBufferSizes & scheduler_compute_capacity,
                              DraftMemoryTelemetry & telemetry);

class DraftMemoryTelemetry {
public:
    void add(ggml_backend_buffer_type_t buft, size_t bytes, DraftMemoryComponent component,
             DraftMemoryInputKind input_kind = DraftMemoryInputKind::None);
    void add_scheduler_history(const DraftSchedulerHistory & history);
    void set_model_source_bytes(uint64_t bytes) { model_source_bytes_ = bytes; }
    DraftMemoryMeasurement finish() const;

private:
    struct DeviceKey {
        ggml_backend_dev_t device = nullptr;
        bool host = false;
    };

    struct DeviceKeyLess {
        bool operator()(const DeviceKey & a, const DeviceKey & b) const {
            if (a.device != b.device) return std::less<ggml_backend_dev_t>{}(a.device, b.device);
            return a.host < b.host;
        }
    };

    struct Bytes {
        uint64_t model = 0;
        uint64_t kv_state = 0;
        uint64_t compute = 0;
        uint64_t scheduler_peak = 0;
        uint64_t scheduler_capacity_changes = 0;
        bool scheduler_compute_observed = false;
        uint64_t input = 0;
        bool dedicated_input = false;
        bool host_rows_input = false;
    };

    std::map<DeviceKey, Bytes, DeviceKeyLess> by_device_;
    uint64_t scheduler_reallocations_same_size_ = 0;
    uint64_t scheduler_reallocations_changed_size_ = 0;
    uint64_t model_source_bytes_ = 0;
};

} // namespace bmoe::detail
