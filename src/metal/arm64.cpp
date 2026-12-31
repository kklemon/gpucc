#include "arm64.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace gpucc {
using std::runtime_error;

static std::string_view spelling(const TokenStreamSoA& ts, uint32_t token) {
    return {ts.d_src + ts.d_off[token], ts.d_len[token]};
}

// Parse prototype types with the same rules that lanes use for definitions.
void ArmUnit::declare(const TokenStreamSoA& ts, uint32_t start, uint32_t end, uint32_t symbol) {
    ArmParser p{ts.d_src, ts.d_kind, ts.d_off, ts.d_len, nullptr};
    p.pos = start;
    p.end = end;
    bool prototype = symbol == UINT32_MAX;
    if (prototype) p.take(TK_EXTERN);
    if (!p.function_type(prototype) || !p.take(prototype ? TK_SEMI : TK_LBRACE) ||
        (prototype && p.pos != end))
        throw runtime_error("unsupported ARM64 function signature");
    auto name = p.name;
    auto key = spelling(ts, name);
    auto entry = symbols.emplace(key, ArmSignature{p.proto, name, symbol});
    if (!entry.second) {
        auto& old = entry.first->second;
        if (p.proto.result != old.type.result || p.proto.arity != old.type.arity ||
            memcmp(p.proto.args, old.type.args, p.proto.arity) || (!prototype && old.symbol != UINT32_MAX))
            throw runtime_error("conflicting ARM64 declaration or definition of " + std::string(key));
        old.declared = std::min(old.declared, name);
        if (!prototype) old.symbol = symbol;
    }
}

ArmSignature& ArmUnit::resolve(const TokenStreamSoA& ts, uint32_t token) {
    auto name = spelling(ts, token);
    auto found = symbols.find(name);
    if (found == symbols.end() || found->second.declared >= token)
        throw runtime_error("undeclared ARM64 callee " + std::string(name));
    return found->second;
}

void ArmUnit::collect(const TokenStreamSoA& ts, const TuDesc& td) {
    uint32_t prev = td.pp_off;
    auto gap = [&](uint32_t next) {
        if (!arm_space(ts.d_src, prev, next))
            throw runtime_error("arm64-darwin requires directive-free C (use -E -P)");
    };
    bool need_types = false;
    uint32_t start = td.tok_start, end = start + td.tok_count - 1;
    for (uint32_t j = start; j < end; ++j) {
        if (ts.d_kind[j] == TK_LPAREN) j = ts.d_match[j];
        else if (ts.d_kind[j] == TK_SEMI) {
            declare(ts, start, j+1, UINT32_MAX);
            for (; start <= j; ++start) {
                gap(ts.d_off[start]);
                prev = ts.d_off[start] + ts.d_len[start];
            }
        } else if (ts.d_kind[j] == TK_LBRACE) {
            gap(ts.d_off[start]);
            uint32_t body = j;
            j = ts.d_match[j];
            prev = ts.d_off[j] + ts.d_len[j];
            if (j+1-start > 1024) throw runtime_error("ARM64 function exceeds 1024 tokens");
            // Route before submission. Both kernels share one command
            // buffer, with no CPU readback between parsing passes.
            // Up to two words per token, with room for return/argument moves.
            bool flow = ts.d_kind[body+1] != TK_RETURN || j+1-start > 48;
            bool calls = false;
            for (uint32_t k = start; k < body && !flow; ++k) {
                auto op = ts.d_kind[k];
                if (op == TK_LBRACK || op == TK_STAR || arm_qualifier(op) ||
                    (arm_type_start(op) && op != TK_INT_KW && op != TK_SIGNED &&
                     op != TK_UNSIGNED && (op != TK_VOID || k == start))) flow = true;
            }
            for (uint32_t k = body+1; k < j; ++k) {
                auto op = ts.d_kind[k];
                if (op == TK_LAND || op == TK_LOR || op == TK_LBRACK || op == TK_SIZEOF ||
                    arm_type_start(op) || (op == TK_SEMI && k+1 != j)) flow = true;
                if (!flow && (op == TK_INT || op == PENDING_LITERAL)) {
                    char c = ts.d_src[ts.d_off[k]+ts.d_len[k]-1];
                    if (ts.d_len[k] >= 10 || c == 'l' || c == 'L') flow = true;
                }
                if (op == TK_IDENT && ts.d_kind[k+1] == TK_LPAREN) {
                    calls = true;
                    if (k != body+2 || ts.d_match[k+1]+2 != j) flow = true;
                }
            }
            need_types |= calls;
            definitions.push_back({{start, j+1}, body, 0, flow, calls});
            if (flow) ++statements;
            else ++leaves;
            start = j+1;
        }
    }
    if (start != end || definitions.empty())
        throw runtime_error("arm64-darwin expects integer function definitions");
    gap(td.pp_off + td.pp_len);
    // Pure arithmetic requires no host type pass. Declarations are also
    // needed to distinguish signed and unsigned results of nested calls.
    if (need_types || !symbols.empty()) {
        symbols.reserve(definitions.size() + symbols.size());
        for (size_t i = 0; i < definitions.size(); ++i) {
            auto range = definitions[i].range;
            declare(ts, range.first, range.end, i);
        }
        // A tail call can reuse the caller's frame only if no conversion
        // is required across the narrow/wide register boundary.
        for (auto& def : definitions) {
            if (def.flow || !def.calls) continue;
            auto& type = resolve(ts, def.body+2).type;
            if (type.result > ARM_UINT ||
                std::any_of(type.args, type.args+type.arity, [](uint8_t t){ return t > ARM_UINT; })) {
                def.flow = true;
                --leaves;
                ++statements;
            }
        }
    }
}

void ArmUnit::stage(const TokenStreamSoA& ts, ArmBatch& batch) {
    size_t simple = first, wide = flow_first;
    for (auto& def : definitions) {
        if (!def.flow) {
            def.index = simple++;
            batch.leaves[def.index] = def.range;
            continue;
        }
        def.index = wide++;
        auto& job = batch.flow[def.index];
        job.range = def.range;
        job.targets = 0;
        if (!def.calls) continue;
        for (uint32_t k = def.body+1; k+1 < job.range.end; ++k) {
            if (ts.d_kind[k] != TK_IDENT || ts.d_kind[k+1] != TK_LPAREN) continue;
            if (job.targets == 32) throw runtime_error("too many direct calls in ARM64 function");
            job.signatures[job.targets++] = resolve(ts, k).type;
        }
    }
}

// Little-endian MH_OBJECT with a single instruction section. Fields follow
// Apple's mach-o/loader.h and mach-o/nlist.h. Emit explicit widths so the
// Linux scalar path can build the same object without a macOS SDK.
Bytes ArmUnit::object(const TokenStreamSoA& ts, const TuDesc& td, const ArmBatch& batch) {
    constexpr uint32_t cmds = 152 + 24 + 24 + 80;
    constexpr uint32_t text = 32 + cmds;
    size_t count = definitions.size();
    std::unordered_set<std::string_view> names;
    if (symbols.empty()) names.reserve(count);
    struct Branch { uint32_t addr, symbol; };
    std::vector<Branch> branches;
    std::vector<std::string_view> undefined;
    auto check_token = [&](uint32_t token) {
        if (token < td.tok_start || token >= td.tok_start + td.tok_count)
            throw runtime_error("invalid ARM64 token index");
    };
    uint32_t size = 0, strings = 1;
    auto site = [&](uint32_t offset, uint32_t token, uint32_t arity) {
        check_token(token);
        auto& sig = resolve(ts, token);
        if (arity != UINT32_MAX && sig.type.arity != arity)
            throw runtime_error("wrong number of arguments for " + std::string(spelling(ts, token)));
        if (sig.symbol == UINT32_MAX) {
            sig.symbol = count + undefined.size();
            auto key = spelling(ts, token);
            undefined.push_back(key);
            strings += key.size() + 2;
        }
        branches.push_back({offset, sig.symbol});
    };
    for (const auto& def : definitions) {
        auto* f = def.flow ? nullptr : &batch.compact[def.index];
        auto* wide = def.flow ? &batch.extended[def.index] : nullptr;
        uint32_t id = wide ? wide->name : f->name;
        check_token(id);
        if ((f && (!f->count || f->count > ArmCode::capacity)) ||
            (wide && (!wide->count || wide->calls > 32 || wide->count > ArmFlowCode::capacity)))
            throw runtime_error("unsupported arm64-darwin statement or expression at byte " +
                                std::to_string(ts.d_off[id] - td.pp_off));
        auto name = spelling(ts, id);
        if (symbols.empty() && !names.insert(name).second)
            throw runtime_error("duplicate definition of " + std::string(name));
        strings += name.size() + 2;
        if (wide) {
            for (uint32_t j = 0; j < wide->calls; ++j) {
                auto call = wide->sites[j];
                if (call.word >= wide->count || wide->words[call.word] != 0x94000000u)
                    throw runtime_error("invalid ARM64 call relocation");
                site(size + call.word*4, call.token, UINT32_MAX);
            }
            size += wide->count * 4;
        } else {
            size += f->count * 4;
            if (f->callee) site(size - 4, f->callee, f->arity);
        }
    }
    // At most 2^20 compact and 2^17 extended functions, source < 1 GiB.
    uint32_t reloc = (text + size + 7) & ~7u, symbols = count + undefined.size();
    uint32_t sym = reloc + 8 * branches.size(), str = sym + 16 * symbols;
    strings = (strings + 7) & ~7u;
    Bytes out(str + strings);
    size_t cursor = 0;
    auto put = [&](uint32_t v) {
        memcpy(out.data()+cursor, &v, 4);
        cursor += 4;
    };
    auto wide = [&](uint32_t v) { put(v); put(0); };

    put(0xfeedfacf); put(0x0100000c); put(0); put(1); // MH_MAGIC_64, ARM64, MH_OBJECT
    put(4); put(cmds); put(0x2000); put(0); // MH_SUBSECTIONS_VIA_SYMBOLS
    put(0x19); put(152); cursor += 16; // LC_SEGMENT_64
    wide(0); wide(size); wide(text); wide(size);
    put(7); put(7); put(1); put(0);
    memcpy(out.data()+cursor, "__text", 6); cursor += 16;
    memcpy(out.data()+cursor, "__TEXT", 6); cursor += 16;
    wide(0); wide(size); put(text); put(2); put(branches.empty() ? 0 : reloc); put(branches.size());
    put(0x80000400); cursor += 12; // S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
    put(0x32); put(24); put(1); put(11 << 16); put(0); put(0); // macOS 11.0
    put(2); put(24); put(sym); put(symbols); put(str); put(strings); // LC_SYMTAB
    put(0xb); put(80); put(0); put(0); put(0); put(count); put(count); put(undefined.size()); // LC_DYSYMTAB
    cursor += 48;
    if (cursor != text) throw runtime_error("invalid Mach-O command layout");

    // Relocations are stored in descending address order. A branch uses
    // a PC-relative 4-byte instruction and a 24-bit external symbol index.
    cursor = reloc;
    for (auto it = branches.rbegin(); it != branches.rend(); ++it) {
        put(it->addr);
        put(0x2d000000u | it->symbol);
    }
    uint32_t addr = 0, offset = 1;
    auto symbol = [&](std::string_view name, uint32_t type, uint32_t value) {
        put(offset);
        put(type);
        wide(value);
        out[str+offset] = '_';
        memcpy(out.data()+str+offset+1, name.data(), name.size());
        offset += name.size() + 2;
    };
    auto copy = [&](const auto& f) {
        memcpy(out.data()+text+addr, f.words, f.count*4);
        symbol(spelling(ts, f.name), 0x10f, addr); // N_SECT | N_EXT, section 1
        addr += f.count*4;
    };
    for (const auto& def : definitions) {
        if (def.flow) copy(batch.extended[def.index]);
        else copy(batch.compact[def.index]);
    }
    for (auto name : undefined) symbol(name, 1, 0); // N_UNDF | N_EXT
    return out;
}
} // namespace gpucc
