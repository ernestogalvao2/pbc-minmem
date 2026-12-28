# Integrating a live processor

The optional C++17 interface in [live_backend.h](../src/live_backend.h) sits after the compiler translates an adaptive Pauli to the current compressed register. The [CPU example](../src/reference_backend.h) implements the operations using a separate gate-by-gate projection. The compiler keeps its classical frame. When an adapter is selected, it delegates the live quantum state and consumes the returned measurement bit without also evolving the fused statevector.

## Session contract

A session covers one executed tableau shot. One borrowed object serves one worker. The object and any controller connection must outlive the call. Planning probes use a separate workspace. Some entirely Clifford samples are resolved classically and never open a device session.

1. `begin_shot()` starts a fresh empty register.
2. `prepare(block)` appends `block.size` magic wires starting at `block.first`. Allocate clean physical wires and maintain a compact-index to wire map. Prepare the state D applied to a tensor product of plus states. D is T, T dagger, CS, CS dagger, CCZ or a single-wire phase of `block.angle` radians. Treat multi-wire inputs as one entangled resource. Fail before modifying the device if capacity or the preparation primitive is unavailable.
3. `measure_release(read)` operates on `read.width` slots with `uint64_t` bitmasks (up to 63 live magic qubits). Bit zero of a mask refers to compact slot zero. Apply H on `h` and S followed by H on `sh`. These masks are disjoint. Then apply CX from every set bit of `controls` into `pivot`. Measure the pivot in Z, return its **physical bit** (0 or 1) and retire it. Leave the other wires in their transformed state. Slot indices above the pivot decrease by one. Updating a lookup table suffices. Reset before reusing the retired physical wire.
4. `end_shot()` releases residual state. It must be nonthrowing and safe after partial initialization. The driver calls it on exceptions as well. Throw for invalid data or an unavailable operation. Never synthesize an outcome on timeout.

Optionally override `choose_pivot(live_sup, slot_ages, width)` to supply calibration- or topology-aware pivots for `--pivot-policy hw-aware` (returning `-1` falls back to default scoring), and `begin_batch_round()` / `end_batch_round()` to handle opt-in parallel commuting-batch readouts (`--batch-readout strict|dag`; default no-ops preserve exact sequential semantics, while `HwReportBackend`, `ProfilingBackend`, and `NoisyLiveBackend` override them for simultaneous readout/RTT and idle-$T_1/T_2$ accounting).

The compiler handles signs and tracks known Z outcomes after release. Ignore `uniform` and `reverse_draw` on an actual device. They synchronize CPU trajectories. `read.gates_feedback` indicates whether this measurement outcome gates an **explicit conditional Clifford** in the compiled pattern (`read.causal_depth` records the longest chain of such explicit conditional-Clifford dependencies, 0 for frame-only). Note that reads marked `gates_feedback = false` can still steer downstream adaptive Pauli bases via Pauli-frame updates after compilation; accordingly, built-in hardware timing models (`HwReportBackend`, `RoutedLiveBackend`, and `demo_adapter`) charge controller and link latency on **every** adaptive read. The state must remain coherent between callbacks within a shot. Returning a sampled bit from a new circuit that started with a fresh register would generally be wrong.

Override `max_live_qubits()` (default 26) if your backend supports up to **63** simultaneous magic wires without dense statevector storage. Built-in adapters and decorators include:
- [profiling_backend.h](../src/profiling_backend.h): `NullBackend` (`<=63` live) and composable `ProfilingBackend` latency/lifetime/feedback-depth decorator.
- [routed_backend.h](../src/routed_backend.h) & [hw_profile.h](../src/hw_profile.h): `RoutedLiveBackend` (zero-SWAP classical slot recycling, KMB 2-approx Steiner-tree routing accounting with exact 4-pass parity fan-in, hardened JSON loader, 4 preset JSON profiles in `profiles/`).
- [noisy_backend.h](../src/noisy_backend.h): modular opt-in Pauli/Kraus trajectory simulator (`--noisy-backend`) and MCMR blast-radius diagnostics.
- [pbc_c_api.h](../src/pbc_c_api.h) & [pbc_minmem.py](../python/pbc_minmem.py): zero-dependency, lock-free, ABI-versioned (`struct_size`) shared C library (`make libpbc` / `pip install .`, exposing `pbc_version()`, `pbc_abi_version()`, `PbcLiveBackendCallbacks` C callback vtable, and compile-once / run-many `PbcCompiledCircuit` handles) plus Python `ctypes` wrapper.
- Opt-in simulation plug-ins under `backends/`: exact distributed MPI ([`backends/mpi/`](../backends/mpi/)), untested CUDA GPU source sketch ([`backends/gpu/`](../backends/gpu/), header-only syntax checked on CPU), and the experimental online compressed-window MPS prototype ([`backends/mps/`](../backends/mps/)).
- [custom_backend_demo.cpp](../examples/custom_backend_demo.cpp) (`make demo-adapter`): standalone 5-platform hardware-budget adapter example illustrating a minimal `MyDevice : LiveBackend` subclass (with `--shots`, `--ctrl-step-us`, `--pivot-policy`, and auto-cleaned scratch staging).

## Connecting the two tasks

For Task 1, pass a pointer as the final argument of `run_pbc_mbqc_prebuilt` in [pbc_compiler.h](../src/pbc_compiler.h), after a null prebuilt pointer for ordinary input. Select `SvMode::Compressed`, one worker, real sampling and no H-gadget option. For Task 2 the corresponding call can be as small as

```cpp
#include "hybrid_cap.h"
cap::CapResult estimate(LiveBackend& device, const std::string& dir) {
    cap::CapOptions o;
    o.backend = &device;
    o.cap = 2;
    o.adaptive = o.opt_sampling = true;
    o.precision = 0.05;
    o.confidence = 0.99;
    o.num_threads = 1;
    o.seed = 7;
    return cap::hybrid_cap(dir, "e2e_ising6x3", o);
}
```

Use a writable `dir` with a trailing slash and the supplied QASM. The optional backend is only implemented on the compressed tableau path. It disables speculative compact-ladder retries on device shots. The controller enforces `backend.max_live_qubits()` (default 26; up to 63) and the hybrid cap before each activation. A narrower device must additionally check its own physical capacity. For a first implementation, see [test_live_backend.cpp](../tests/test_live_backend.cpp) for a scripted device and error propagation.

## Counter definitions

The reference option appends a single line starting with `Reference backend: ` followed by JSON. All counts except the peak are totals over the invocation.

| Field | Meaning |
| --- | --- |
| `sessions` | Tableau shots opened on the adapter, excluding probes and purely classical shortcuts. |
| `peak_live` | Highest number of simultaneous magic wires, including fresh blocks before projection. |
| `prepared_qubits` | Sum of widths of appended resources. |
| `read_release` | Number of destructive pivot reads with an outcome returned. |
| `basis_s`, `basis_h` | Individual basis-change operations, including both for an S-then-H slot. |
| `parity_cx` | CX operations in the parity reductions. Excludes all synthesis, routing and state preparation. |

A count of calls gives an upper-level workload. It does not establish minimum adaptive depth. A platform may fuse several actions, batch independent shots or need additional control operations.

## Acceptance checks for a site adapter

Run the deterministic scripted tests first. On a local emulator, compare the two-bit example against trusted probabilities and small single-output fixtures. Include a superposition, a nontrivial parity, a recycled slot, a controlled phase, and a forced failure. Compare distributions and uncertainty intervals on actual devices. Record native gates, physical peak, reset success, delay from measurement to conditional action, per-qubit dwell time (`--pivot-policy oldest` vs `newest`), shot rejection rules and queue time.
