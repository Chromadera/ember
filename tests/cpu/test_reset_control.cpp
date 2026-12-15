// ResetControl sequencing (scheduler reset control plane, no GPU):
// coalescing of racing requests, a request arriving while a reset is being
// processed, and monotonic completion. The worker-side Engine reset itself
// is exercised by test_scheduler on hardware.
#include "ember/scheduler.h"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

} // namespace

int main() {
    using ember::ResetControl;

    { // idle: nothing pending, consume is a no-op
        ResetControl rc;
        check(!rc.pending(), "initially not pending");
        check(rc.consume() == 0u, "consume with nothing pending returns 0");
        check(!rc.completed_at_least(1), "nothing completed initially");
    }
    { // single request: pending until consumed, satisfied only after complete()
        ResetControl rc;
        const uint64_t seq = rc.request();
        check(seq == 1u, "first request gets sequence 1");
        check(rc.pending(), "pending after request");
        check(!rc.completed_at_least(seq), "not satisfied before processing");
        check(rc.consume() == seq, "consume returns the requested sequence");
        check(!rc.pending(), "consume clears pending");
        check(rc.consume() == 0u, "second consume returns 0");
        check(!rc.completed_at_least(seq), "consume alone does not satisfy waiters");
        rc.complete(seq);
        check(rc.completed_at_least(seq), "satisfied after complete()");
        check(!rc.completed_at_least(seq + 1), "later sequences not satisfied yet");
    }
    { // two resets racing before consumption coalesce into one
        ResetControl rc;
        const uint64_t a = rc.request();
        const uint64_t b = rc.request();
        check(b == a + 1, "sequences increase monotonically");
        check(rc.consume() == b, "coalesced consume returns the latest sequence");
        rc.complete(b);
        check(rc.completed_at_least(a) && rc.completed_at_least(b),
              "both racing waiters satisfied by the single reset");
    }
    { // request arriving while a reset is being processed stays pending
        ResetControl rc;
        const uint64_t a = rc.request();
        check(rc.consume() == a, "first reset consumed");
        const uint64_t b = rc.request(); // arrives mid-processing
        check(rc.pending(), "mid-processing request is pending");
        rc.complete(a);
        check(rc.completed_at_least(a), "first waiter satisfied");
        check(!rc.completed_at_least(b), "second waiter not satisfied by first reset");
        check(rc.consume() == b, "second reset consumed at the next boundary");
        rc.complete(b);
        check(rc.completed_at_least(b), "second waiter satisfied after its reset");
    }
    { // completion is monotonic: a stale complete() cannot regress it
        ResetControl rc;
        rc.request();
        rc.complete(5);
        rc.complete(3);
        check(rc.completed_at_least(5), "completion does not regress");
    }

    if (failures != 0) {
        std::fprintf(stderr, "[test_reset_control] %d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("[test_reset_control] ALL CHECKS PASSED\n");
    return 0;
}
