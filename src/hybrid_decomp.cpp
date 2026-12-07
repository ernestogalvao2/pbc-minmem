// hybrid_decomp.cpp — see hybrid_decomp.h.

#include "hybrid_decomp.h"

#include <cmath>
#include <stdexcept>

static VirtualDecomp make_t(bool dagger) {
    // |A><A| = 1/2 |+><+| + (1-sqrt2)/2 |-><-| + 1/sqrt2 |+i><+i|   (T)
    // |A†><A†| : same weights with |+i> -> |-i>                         (T†)
    // Constants and gate strings exactly as in PBC_cpp_opt's hybrid_pbc
    // (bit-identical sampling for T).
    static constexpr double SQRT2 = 1.4142135623730950488;
    VirtualDecomp d;
    d.weights = {0.5, (1.0 - SQRT2) / 2.0, 1.0 / SQRT2};
    d.probs = {SQRT2 / 4.0, (2.0 - SQRT2) / 4.0, 0.5};
    d.preps = {{{'h', 0, -1}},
               {{'h', 0, -1}, {'s', 0, -1}, {'s', 0, -1}},
               dagger ? std::vector<PrepGate>{{'h', 0, -1}, {'s', 0, -1}, {'s', 0, -1}, {'s', 0, -1}}
                      : std::vector<PrepGate>{{'h', 0, -1}, {'s', 0, -1}}};
    d.l1 = SQRT2;
    d.l1_sq = 2.0;
    return d;
}

static VirtualDecomp make_generated(const char* name) {
    VirtualDecomp d;
    d.l1 = 0.0;
    for (const auto& t : stab_decomposition_table(name)) {
        d.weights.push_back(t.w);
        d.probs.push_back(std::abs(t.w));
        d.preps.push_back(t.prep);
        d.l1 += std::abs(t.w);
    }
    d.l1_sq = d.l1 * d.l1;
    return d;
}

const VirtualDecomp& virtual_decomp(GadgetKind kind) {
    static const VirtualDecomp t = make_t(false), tdg = make_t(true),
                               cs = make_generated("cs"), csdg = make_generated("csdg"),
                               ccz = make_generated("ccz");
    switch (kind) {
        case GadgetKind::T:    return t;
        case GadgetKind::Tdg:  return tdg;
        case GadgetKind::CS:   return cs;
        case GadgetKind::CSdg: return csdg;
        case GadgetKind::CCZ:  return ccz;
        case GadgetKind::Rot:  break;   // [M5] rotations are not supported by Task 2
    }
    throw std::logic_error("virtual_decomp: no decomposition for this GadgetKind");
}

double virtual_cost_per_qubit(GadgetKind kind) {
    return std::pow(virtual_decomp(kind).l1_sq, 1.0 / gadget_size(kind));
}

std::vector<std::string> virtual_prep_lines(GadgetKind kind, int choice, int first) {
    const auto& d = virtual_decomp(kind);
    auto qs = [&](int local) { return "q_stab[" + std::to_string(first + local) + "]"; };
    std::vector<std::string> out;
    for (const auto& g : d.preps.at(choice)) {
        switch (g.op) {
            case 'h': out.push_back("h " + qs(g.a) + ";\n"); break;
            case 's': out.push_back("s " + qs(g.a) + ";\n"); break;
            case 'c': out.push_back("cx " + qs(g.a) + "," + qs(g.b) + ";\n"); break;
            default: throw std::logic_error("virtual_prep_lines: bad op");
        }
    }
    return out;
}
