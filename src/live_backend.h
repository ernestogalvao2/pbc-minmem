#pragma once
#include "gadgets.h"
#include <cstdint>

// Borrowed, synchronous, one shot at a time. See docs/backend.md.
struct LiveRead {
    int width, pivot;
    uint64_t h, sh, controls; // H, or S then H, followed by CX(control,pivot)
    // Optional simulator hints for matching seeded reference trajectories.
    // A physical backend ignores both and always returns the raw Z bit.
    double uniform;
    bool reverse_draw;
    // True when this measurement gates an explicit conditional Clifford correction
    // in the gadgetized circuit; false for measurements that only update the
    // classical Pauli frame or output bitstring. Note: in adaptive PBC, frame-only
    // measurements are still consumed by the classical controller and can steer
    // downstream measurement bases, so link and controller latency apply to all reads.
    bool gates_feedback = false;
    // Causal depth along explicit conditional-Clifford chains (0 when gates_feedback is false).
    int causal_depth = 0;
};

struct LiveBackend {
    virtual ~LiveBackend() = default;
    // Maximum simultaneous live magic qubits this backend supports (compressed
    // frame bitmasks support up to 63; dense CPU reference defaults to 26).
    virtual int max_live_qubits() const { return 26; }
    virtual void begin_shot() = 0;
    // Append D|+>^size at compact indices [block.first, block.first+size).
    virtual void prepare(const MagicBlock& block) = 0;
    // Apply basis changes and parity network, read and release pivot.
    // Preserve the other wires in order, with indices above pivot shifted down.
    virtual int measure_release(const LiveRead& read) = 0;
    // Optional parallel commuting-batch round delimiters.
    // Between begin_batch_round() and end_batch_round(), all prepare() calls
    // represent simultaneous magic-block preparations and all measure_release()
    // calls form a single jointly-diagonalized Clifford circuit followed by one
    // simultaneous Z-readout and one controller RTT. Backends that do not override
    // these hooks execute each prepare() and measure_release() sequentially with
    // identical quantum semantics.
    virtual void begin_batch_round() {}
    virtual void end_batch_round() {}
    // Optional hardware-assisted pivot selector for PivotPolicy::HwAware.
    // Returns a compact slot index in live_sup, or -1 to fall back to default scoring.
    virtual int choose_pivot(uint64_t /*live_sup*/, const int* /*slot_ages*/, int /*width*/) {
        return -1;
    }
    // Release any residual resources, including after a failed shot.
    virtual void end_shot() noexcept = 0;
};
