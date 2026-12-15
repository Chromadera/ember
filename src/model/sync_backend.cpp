// ember — EventSplitSyncBackend implementation.
#include "ember/sync_backend.h"

namespace ember {

EventSplitSyncBackend::EventSplitSyncBackend(rt::Device& device)
    : device_(device), step_event_(device.make_event()) {}

EventSplitSyncBackend::~EventSplitSyncBackend() {
    if (step_event_ != nullptr) {
        device_.destroy_event(step_event_);
        step_event_ = nullptr;
    }
}

void EventSplitSyncBackend::on_layer_begin(uint32_t layer_idx, rt::StreamHandle compute_stream) {
    (void)layer_idx;
    if (pending_host_event_ != nullptr) {
        device_.wait_event(compute_stream, pending_host_event_);
        pending_host_event_ = nullptr;
    }
}

void EventSplitSyncBackend::on_layer_end(uint32_t layer_idx, rt::StreamHandle compute_stream) {
    (void)layer_idx;
    (void)compute_stream;
}

void EventSplitSyncBackend::wait_host_event(rt::StreamHandle stream) {
    if (pending_host_event_ != nullptr) {
        device_.wait_event(stream, pending_host_event_);
        pending_host_event_ = nullptr;
    }
}

void EventSplitSyncBackend::record_and_sync(rt::StreamHandle stream) {
    device_.record_event(step_event_, stream);
    device_.sync_event(step_event_);
}

} // namespace ember
