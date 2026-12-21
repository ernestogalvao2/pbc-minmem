#pragma once
#include "live_backend.h"
#include "statevector.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ostream>
#include <stdexcept>

// Transparent gate-by-gate CPU adapter. Separate from the fused projection kernel.
class ReferenceBackend final : public LiveBackend {
    std::vector<Statevector::Complex> a;
    int width = 0, peak = 0;
    uint64_t sessions = 0, prep = 0, reads = 0, cx = 0, h = 0, s = 0;
public:
    void begin_shot() override {
        a.assign(1, {1,0});
        width = 0;
        ++sessions;
    }
    void prepare(const MagicBlock& b) override {
        if (b.first != width || b.size != gadget_size(b.kind))
            throw std::logic_error("reference: invalid block");
        Statevector resource(b.size);
        prepare_magic_block(resource, {b.kind,0,b.size,b.angle});
        const auto n = a.size();
        std::vector<Statevector::Complex> out(n * resource.amps.size());
        for (size_t k = 0; k < resource.amps.size(); ++k)
            for (size_t j = 0; j < n; ++j)
                out[k*n+j] = a[j]*resource.amps[k];
        a.swap(out);
        width += b.size;
        prep += b.size;
        peak = std::max(peak, width);
    }
    int measure_release(const LiveRead& r) override {
        if (width != r.width || r.pivot < 0 || r.pivot >= width ||
            (r.h & r.sh) || (width < 64 && ((r.h|r.sh|r.controls) >> width)) ||
            ((r.controls >> r.pivot) & 1ULL))
            throw std::logic_error("reference: invalid read");
        Statevector v(std::move(a));
        for (int q = 0; q < width; ++q) {
            if ((r.sh >> q) & 1) { v.s(q); ++s; }
            if (((r.h|r.sh) >> q) & 1) { v.h(q); ++h; }
        }
        for (int q = 0; q < width; ++q)
            if ((r.controls >> q) & 1) { v.cx(q,r.pivot); ++cx; }
        const double p = std::clamp(v.prob0(r.pivot), 0., 1.);
        const int bit = r.reverse_draw ? (r.uniform < 1-p) : (r.uniform >= p);
        const double weight = bit ? 1-p : p;
        if (!(weight > 0)) throw std::runtime_error("reference: empty projection");
        const size_t mask = size_t{1} << r.pivot;
        a.resize(v.amps.size()/2);
        const double scale = 1/std::sqrt(weight);
        for (size_t i = 0; i < a.size(); ++i) {
            const size_t lo = i & (mask-1);
            a[i] = v.amps[2*(i-lo)+lo+bit*mask]*scale;
        }
        ++reads;
        --width;
        return bit;
    }
    void end_shot() noexcept override { a.clear(); width = 0; }
    void report(std::ostream& out) const {
        out << "Reference backend: {\"schema\":1,\"backend\":\"cpu-reference\""
            << ",\"sessions\":" << sessions << ",\"peak_live\":" << peak
            << ",\"prepared_qubits\":" << prep << ",\"read_release\":" << reads
            << ",\"basis_h\":" << h << ",\"basis_s\":" << s
            << ",\"parity_cx\":" << cx << "}\n";
    }
};
