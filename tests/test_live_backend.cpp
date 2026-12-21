#include "../src/hybrid_cap.h"
#include "../src/reference_backend.h"
#include "test_dirs.h"
#include <iostream>
#include <stdexcept>
#include <string>

static void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

// No statevector. Check that the bit returned by an external implementation
// really controls the result and that each failure is followed by cleanup.
struct Scripted : LiveBackend {
    int bit = 0, starts = 0, stops = 0, prepared = 0, reads = 0;
    void begin_shot() override { ++starts; }
    void prepare(const MagicBlock& b) override {
        require(b.first == 0 && b.size == 1, "unexpected toy block");
        ++prepared;
    }
    int measure_release(const LiveRead& r) override {
        require(r.width == 1 && r.pivot == 0, "bad pivot");
        ++reads;
        return bit;
    }
    void end_shot() noexcept override { ++stops; }
};

int main() {
    const auto toy = isolated_dir("circuits/ToyExample1/", "test_live_backend");
    Scripted fake;
    auto run = [&]() {
        return run_pbc_mbqc_prebuilt(toy, "Toy1-input", "msi","summary","resources",
                                      1,0,false,-1,7,1,false,20,SvMode::Compressed,nullptr,&fake);
    };
    auto a = run().histogram;
    fake.bit = 1;
    require(run().histogram != a, "raw read ignored");
    fake.bit = 2;
    bool failed = false;
    try { run(); }
    catch (const std::runtime_error& e) { failed = std::string(e.what()).find("binary") != std::string::npos; }
    require(failed && fake.starts == 3 && fake.stops == 3 &&
            fake.prepared == 3 && fake.reads == 3, "probes or cleanup");
    const auto dir = isolated_dir("tests/cap/","test_live_backend");
    ReferenceBackend ref;
    cap::CapOptions o;
    o.precision = .05; o.confidence = .99; o.seed = 7; o.opt_sampling = true;
    for (auto name : {"e2e_ising6x3","e2e_ising8","e2e_heis8","e2e_tfim2d_3x3"}) {
        o.cap = std::string(name)=="e2e_heis8" ? 4 :
                std::string(name)=="e2e_ising6x3" ? 2 : 1;
        for (bool adaptive : {false,true}) {
            o.adaptive = adaptive;
            o.backend = nullptr;
            const auto native = cap::hybrid_cap(dir, name, o);
            o.backend = &ref;
            const auto other = cap::hybrid_cap(dir, name, o);
            require(!other.n_over_cap && native.live_max == other.live_max &&
                    native.xi == other.xi, "signed sample mismatch");
        }
    }
    o.num_threads = 2;
    failed = false;
    try { cap::hybrid_cap(dir, "e2e_ising6x3", o); }
    catch (const std::invalid_argument&) { failed = true; }
    require(failed, "shared device must be rejected");
    std::cout << "Live backend checks passed (bit injection, cleanup, eight signed vectors, worker guard)\n";
}
