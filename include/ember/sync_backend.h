// ember — Synchronization backend abstraction (Phase 1 default + Phase 4 seam).
//
// Abstracts stream/event synchronization around layer execution and host-to-device
// transfers (DESIGN §5.3, BUILD_PLAN Phase 1). Phase 1 uses EventSplitSyncBackend
// backed by rt::Device streams and events with zero overhead when no asynchronous
// expert/table prefetch is active.
#pragma once

#include "ember/runtime.h"

#include <cstdint>

namespace ember {

class SyncBackend {
public:
    virtual ~SyncBackend() = default;

    virtual const char* name() const = 0;

    // Layer-boundary hooks called before and after each decoder layer on `compute_stream`.
    virtual void on_layer_begin(uint32_t layer_idx, rt::StreamHandle compute_stream) = 0;
    virtual void on_layer_end(uint32_t layer_idx, rt::StreamHandle compute_stream) = 0;

    // Make `stream` wait on any pending host/copy event (Phase 4 seam; no-op when none).
    virtual void wait_host_event(rt::StreamHandle stream) = 0;

    // Record an event on `stream` and block host execution until it completes.
    virtual void record_and_sync(rt::StreamHandle stream) = 0;
};

// Phase 1 default synchronization backend built on rt::Device streams/events.
class EventSplitSyncBackend final : public SyncBackend {
public:
    explicit EventSplitSyncBackend(rt::Device& device);
    ~EventSplitSyncBackend() override;

    EventSplitSyncBackend(const EventSplitSyncBackend&) = delete;
    EventSplitSyncBackend& operator=(const EventSplitSyncBackend&) = delete;

    const char* name() const override { return "event-split"; }

    void on_layer_begin(uint32_t layer_idx, rt::StreamHandle compute_stream) override;
    void on_layer_end(uint32_t layer_idx, rt::StreamHandle compute_stream) override;
    void wait_host_event(rt::StreamHandle stream) override;
    void record_and_sync(rt::StreamHandle stream) override;

    // Arm an external event to be waited on by the next wait_host_event() call.
    void arm_host_event(rt::EventHandle ev) { pending_host_event_ = ev; }

private:
    rt::Device& device_;
    rt::EventHandle step_event_ = nullptr;
    rt::EventHandle pending_host_event_ = nullptr;
};

} // namespace ember
