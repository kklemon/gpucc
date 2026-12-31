#include "arm64.hpp"
#include "arm64_macho.hpp"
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
void ArmUnit::declare(const TokenStreamSoA& ts, uint32_t start, uint32_t end, uint32_t symbol, bool local) {
    ArmEmitter<ArmFlowCode> p{ts.d_src, ts.d_kind, ts.d_off, ts.d_len, nullptr};
    p.pos = start;
    p.end = end;
    bool prototype = symbol == UINT32_MAX;
    uint32_t base = arm_specifier(p);
    if (base == ARM_INVALID) throw runtime_error("invalid ARM64 return type");
    do {
        if (!p.function_type(prototype, base)) throw runtime_error("unsupported ARM64 function signature");
        auto name = p.name;
        auto key = spelling(ts, name);
        if (global_names.count(key)) throw runtime_error("conflicting declarations of " + std::string(key));
        auto entry = symbols.emplace(key, ArmSignature{p.proto, name, symbol, local});
        if (!entry.second) {
            auto& old = entry.first->second;
            if ((local && !old.local && old.declared < name) || p.proto.result != old.type.result || p.proto.arity != old.type.arity ||
                p.proto.variadic != old.type.variadic ||
                memcmp(p.proto.args, old.type.args, p.proto.arity) || (!prototype && old.symbol != UINT32_MAX))
                throw runtime_error("conflicting ARM64 declaration or definition of " + std::string(key));
            old.declared = std::min(old.declared, name);
            if (!prototype) old.symbol = symbol;
        }
    } while (prototype && p.take(TK_COMMA));
    if (!p.take(prototype ? TK_SEMI : TK_LBRACE) || (prototype && p.pos != end))
        throw runtime_error("unsupported ARM64 function declaration");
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
    while (start < end) {
        bool local = false, ext = false, inlined = false;
        while (start < end) {
            uint8_t op = ts.d_kind[start];
            if (op == TK_STATIC && !ext && !local) local = true;
            else if (op == TK_EXTERN && !local && !ext) ext = true;
            else if (op == TK_INLINE && !inlined) inlined = true;
            else break;
            gap(ts.d_off[start]);
            prev = ts.d_off[start] + ts.d_len[start];
            ++start;
        }
        bool initializer = false, function = false;
        uint32_t j = start;
        for (; j < end; ++j) {
            uint8_t op = ts.d_kind[j];
            if (op == TK_SEMI || (!initializer && op == TK_LBRACE)) break;
            if (op == TK_ASSIGN) initializer = true;
            if (op == TK_LPAREN && !initializer) function = true;
            if (op == TK_LPAREN || op == TK_LBRACE || op == TK_LBRACK) {
                if (ts.d_match[j] <= j || ts.d_match[j] >= end)
                    throw runtime_error("unmatched ARM64 declaration delimiter");
                j = ts.d_match[j];
            }
        }
        if (j == end) throw runtime_error("incomplete ARM64 declaration");
        else if (ts.d_kind[j] == TK_SEMI) {
            if (function) declare(ts, start, j+1, UINT32_MAX, local);
            else if (!inlined) variable(ts, start, j+1, local, ext);
            else throw runtime_error("invalid inline variable");
            for (; start <= j; ++start) {
                gap(ts.d_off[start]);
                prev = ts.d_off[start] + ts.d_len[start];
            }
        } else if (ts.d_kind[j] == TK_LBRACE) {
            gap(ts.d_off[start]);
            uint32_t body = j;
            j = ts.d_match[j];
            if (j <= body || j >= end) throw runtime_error("unmatched ARM64 function body");
            prev = ts.d_off[j] + ts.d_len[j];
            if (j+1-start > 16384) throw runtime_error("ARM64 function exceeds 16384 tokens");
            // Route before submission. Both kernels share one command
            // buffer, with no CPU readback between parsing passes.
            // Up to two words per token, with room for return/argument moves.
            bool flow = ts.d_kind[body+1] != TK_RETURN || j+1-start > 48;
            uint32_t calls = 0;
            uint32_t ref_start = refs.size();
            uint32_t commas = 0;
            for (uint32_t k = start; k < body && !flow; ++k) {
                auto op = ts.d_kind[k];
                if (op == TK_ELLIPSIS || (op == TK_COMMA && ++commas >= 8) ||
                    op == TK_LBRACK || op == TK_STAR || arm_qualifier(op) ||
                    (arm_type_start(op) && op != TK_INT_KW && op != TK_SIGNED &&
                     op != TK_UNSIGNED && (op != TK_VOID || k == start))) flow = true;
            }
            for (uint32_t k = body+1; k < j; ++k) {
                auto op = ts.d_kind[k];
                if (op == TK_INC || op == TK_DEC || op == TK_QUEST ||
                    (op >= TK_ASSIGN && op <= TK_OR_ASSIGN) ||
                    (op >= TK_BUILTIN_BSWAP16 && op <= TK_BUILTIN_BSWAP64) ||
                    op == TK_LAND || op == TK_LOR || op == TK_LBRACK || op == TK_SIZEOF ||
                    arm_type_start(op) || (op == TK_SEMI && k+1 != j)) flow = true;
                if (!flow && (op == TK_INT || op == PENDING_LITERAL)) {
                    char c = ts.d_src[ts.d_off[k]+ts.d_len[k]-1];
                    if (ts.d_len[k] >= 10 || c == 'l' || c == 'L') flow = true;
                }
                if (op == TK_FLOAT || op == PENDING_LITERAL) {
                    auto v = arm_real(spelling(ts, k));
                    if (v.type != ARM_INVALID) {
                        refs.push_back({k, uint32_t(v.value), v.type, uint32_t(v.value >> 32)});
                        flow = true;
                    }
                }
                if (op == TK_STR) {
                    uint32_t token = k;
                    auto index = string_literal(ts, k, j);
                    refs.push_back({token, index, ARM_CHAR | (globals[index].count << 9)});
                    --k;
                    flow = true;
                } else if (op == TK_IDENT && !global_names.empty()) {
                    auto found = global_names.find(spelling(ts, k));
                    if (found != global_names.end()) {
                        auto& g = globals[found->second];
                        auto t = g.type | (g.count ? g.count << 9 : uint32_t(ARM_LVALUE));
                        refs.push_back({k, found->second, t});
                        flow = true;
                    }
                }
                if (op == TK_IDENT && ts.d_kind[k+1] == TK_LPAREN) {
                    ++calls;
                    if (k != body+2 || ts.d_match[k+1]+2 != j) flow = true;
                }
            }
            need_types |= calls != 0;
            definitions.push_back({{start, j+1}, body, 0, flow, local, calls,
                                   ref_start, uint32_t(refs.size()-ref_start)});
            if (flow) ++statements;
            else ++leaves;
            start = j+1;
        }
    }
    if (start != end || (definitions.empty() && globals.empty()))
        throw runtime_error("arm64-darwin expects object or function definitions");
    gap(td.pp_off + td.pp_len);
    // Pure arithmetic requires no host type pass. Declarations are also
    // needed to distinguish signed and unsigned results of nested calls.
    if (need_types || !symbols.empty() || !global_names.empty()) {
        symbols.reserve(definitions.size() + symbols.size());
        for (size_t i = 0; i < definitions.size(); ++i) {
            auto range = definitions[i].range;
            declare(ts, range.first, range.end, i, definitions[i].local);
        }
        for (auto& pair : symbols) {
            auto& sig = pair.second;
            if (sig.symbol != UINT32_MAX) definitions[sig.symbol].local = sig.local;
        }
        // A tail call can reuse the caller's frame only if no conversion
        // is required across the narrow/wide register boundary.
        for (auto& def : definitions) {
            if (def.flow || !def.calls) continue;
            auto& type = resolve(ts, def.body+2).type;
            if (type.result > ARM_UINT || type.arity > 8 || type.variadic ||
                std::any_of(type.args, type.args+type.arity, [](uint8_t t){ return t > ARM_UINT; })) {
                def.flow = true;
                --leaves;
                ++statements;
            }
        }
    }
    if (statements) {
        for (const auto& def : definitions) {
            if (def.flow) plan.append({def.calls, def.bindings, def.capacity()});
        }
    }
}

void ArmUnit::stage(const TokenStreamSoA& ts, ArmBatch& batch) {
    size_t simple = first, wide = flow_first;
    ArmPlan cursor = base;
    for (auto& def : definitions) {
        if (!def.flow) {
            def.index = simple++;
            batch.leaves[def.index] = def.range;
            continue;
        }
        def.index = wide++;
        auto& job = batch.flow[def.index];
        job = {def.range, def.calls, def.bindings, uint32_t(cursor.targets),
               uint32_t(cursor.bindings), uint32_t(cursor.words), def.capacity()};
        cursor.append({def.calls, def.bindings, def.capacity()});
        for (uint32_t i = 0; i < def.bindings; ++i) {
            auto ref = refs[def.refs+i];
            if (!arm_fp(ref.type) && globals[ref.index].section == MachImage::undefined) ref.index |= ARM_IMPORT;
            batch.refs[job.first_ref+i] = ref;
        }
        if (!def.calls) continue;
        uint32_t n = 0;
        for (uint32_t k = def.body+1; k+1 < job.range.end; ++k) {
            if (ts.d_kind[k] != TK_IDENT || ts.d_kind[k+1] != TK_LPAREN) continue;
            if (n >= def.calls) throw runtime_error("unexpected ARM64 call");
            batch.signatures[job.first_target+n++] = resolve(ts, k).type;
        }
        if (n != def.calls) throw runtime_error("invalid ARM64 call count");
    }
}

Bytes ArmUnit::object(const TokenStreamSoA& ts, const TuDesc& td, const ArmBatch& batch) {
    MachImage image;
    auto& text = image.sections[MachImage::text];
    image.symbols.reserve(definitions.size()+globals.size());
    std::unordered_set<std::string_view> names;
    if (symbols.empty()) names.reserve(definitions.size());
    auto check_token = [&](uint32_t token) {
        if (token < td.tok_start || token >= td.tok_start + td.tok_count)
            throw runtime_error("invalid ARM64 token index");
    };
    // Function symbol handles match definition indices. MachImage remaps
    // them into the local, public and undefined partitions at serialization.
    for (const auto& def : definitions) {
        auto* f = def.flow ? nullptr : &batch.compact[def.index];
        auto* wide = def.flow ? &batch.extended[def.index] : nullptr;
        uint32_t id = wide ? wide->name : f->name;
        check_token(id);
        if ((f && (!f->count || f->count > ArmCode::capacity)) ||
            (wide && (!wide->count || wide->calls > def.calls+def.bindings || wide->count > def.capacity())))
            throw runtime_error("unsupported arm64-darwin statement or expression at byte " +
                                std::to_string(ts.d_off[id] - td.pp_off));
        auto name = spelling(ts, id);
        if (symbols.empty() && !names.insert(name).second)
            throw runtime_error("duplicate definition of " + std::string(name));
        image.add(name, MachImage::text, text.size, def.local);
        text.size += (wide ? wide->count : f->count)*4;
    }
    for (auto& g : globals) {
        if (g.section == MachImage::undefined) continue;
        uint32_t stride = arm_size(g.type);
        g.offset = image.allocate(g.section, stride*(g.count ? g.count : 1), stride);
        g.symbol = image.add(g.name, g.section, g.offset, g.local);
    }
    auto object_symbol = [&](Global& g) {
        if (g.symbol == UINT32_MAX) g.symbol = image.add(g.name);
        return g.symbol;
    };
    for (const auto& g : globals) {
        for (auto addr : g.addresses) {
            auto symbol = object_symbol(globals.at(addr.target));
            image.sections[g.section].fixups.push_back({g.offset+addr.offset, MachImage::address, symbol});
        }
    }
    auto branch = [&](uint32_t offset, uint32_t token, uint32_t arity) {
        check_token(token);
        auto& sig = resolve(ts, token);
        if (arity != UINT32_MAX && sig.type.arity != arity)
            throw runtime_error("wrong number of arguments for " + std::string(spelling(ts, token)));
        if (sig.symbol == UINT32_MAX) {
            if (sig.local) throw runtime_error("undefined static ARM64 function");
            sig.symbol = image.add(spelling(ts, token));
        }
        text.fixups.push_back({offset, MachImage::branch, sig.symbol});
    };
    uint32_t offset = 0;
    for (const auto& def : definitions) {
        if (!def.flow) {
            auto& f = batch.compact[def.index];
            offset += f.count*4;
            if (f.callee) branch(offset-4, f.callee, f.arity);
            continue;
        }
        auto& f = batch.extended[def.index];
        auto& job = batch.flow[def.index];
        auto* sites = batch.sites + job.first_target + job.first_ref;
        auto* words = batch.words + job.first_word;
        for (uint32_t j = 0; j < f.calls; ++j) {
            auto site = sites[j];
            uint32_t word = site.word & ~ARM_DATA_SITE;
            if (site.word & ARM_DATA_SITE) {
                auto& g = globals.at(site.token);
                bool ext = g.section == MachImage::undefined;
                if (word+1 >= f.count || (words[word] & ~31u) != 0x90000000u ||
                    (words[word+1] & ~1023u) != (ext ? 0xf9400000u : 0x91000000u))
                    throw runtime_error("invalid ARM64 data relocation");
                uint32_t symbol = object_symbol(g);
                text.fixups.push_back({offset+word*4, ext ? MachImage::got : MachImage::page, symbol});
                text.fixups.push_back({offset+word*4+4, ext ? MachImage::gotoff : MachImage::pageoff, symbol});
            } else {
                if (word >= f.count || words[word] != 0x94000000u)
                    throw runtime_error("invalid ARM64 call relocation");
                branch(offset+word*4, site.token, UINT32_MAX);
            }
        }
        offset += f.count*4;
    }
    Bytes out = image.layout();
    uint32_t pos = image.content;
    for (const auto& def : definitions) {
        auto index = def.index;
        auto* code = def.flow ? batch.words + batch.flow[index].first_word : batch.compact[index].words;
        auto count = def.flow ? batch.extended[index].count : batch.compact[index].count;
        memcpy(out.data()+pos, code, count*4);
        pos += count*4;
    }
    for (const auto& g : globals) {
        if (!g.bytes.empty())
            memcpy(out.data()+image.content+image.sections[g.section].addr+g.offset, g.bytes.data(), g.bytes.size());
    }
    return out;
}
} // namespace gpucc
