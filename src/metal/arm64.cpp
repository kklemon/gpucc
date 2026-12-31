#include "arm64.hpp"
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace gpucc {
using std::runtime_error;

// Use the existing delimiter index to skip whole parameter lists and
// bodies. The lane must consume the entire range, including its signature.
void ArmUnit::collect(const TokenStreamSoA& ts, const TuDesc& td, std::vector<ArmJob>& jobs) {
    uint32_t prev = td.pp_off;
    auto gap = [&](uint32_t next) {
        if (!arm_space(ts.d_src, prev, next))
            throw runtime_error("arm64-darwin requires directive-free C (use -E -P)");
    };
    first = jobs.size();
    uint32_t start = td.tok_start, end = start + td.tok_count - 1;
    // Only leading explicit external prototypes with 32-bit parameter
    // and return types. The linker resolves the target in another object.
    ArmParser p{ts.d_src, ts.d_kind, ts.d_off, ts.d_len, nullptr};
    p.pos = start;
    p.end = end;
    auto expect = [](bool ok) {
        if (!ok) throw runtime_error("expected extern integer prototype for arm64-darwin");
    };
    while (p.take(TK_EXTERN)) {
        expect(p.int_type() && p.peek() == TK_IDENT);
        auto name = p.pos++;
        expect(p.take(TK_LPAREN));
        uint32_t arity = 0;
        if (!p.take(TK_VOID)) {
            do {
                expect(arity < 8 && p.int_type());
                p.take(TK_IDENT);
                ++arity;
            } while (p.take(TK_COMMA));
        }
        expect(p.take(TK_RPAREN) && p.take(TK_SEMI));
        std::string_view key(ts.d_src + ts.d_off[name], ts.d_len[name]);
        expect(imports.emplace(key, ArmImport{arity, 0}).second);
        for (; start < p.pos; ++start) {
            gap(ts.d_off[start]);
            prev = ts.d_off[start] + ts.d_len[start];
        }
    }
    for (uint32_t j = start; j < end; ++j) {
        if (ts.d_kind[j] == TK_LPAREN) j = ts.d_match[j];
        else if (ts.d_kind[j] == TK_LBRACE) {
            gap(ts.d_off[start]);
            j = ts.d_match[j];
            prev = ts.d_off[j] + ts.d_len[j];
            if (jobs.size() >= (1u << 20)) throw runtime_error("too many ARM64 functions in batch");
            jobs.push_back({start, j+1});
            start = j+1;
        }
    }
    if (start != end || jobs.size() == first)
        throw runtime_error("arm64-darwin expects integer function definitions");
    gap(td.pp_off + td.pp_len);
}

// Little-endian MH_OBJECT with a single instruction section. Fields follow
// Apple's mach-o/loader.h and mach-o/nlist.h. Emit explicit widths so the
// Linux scalar path can build the same object without a macOS SDK.
Bytes ArmUnit::object(const TokenStreamSoA& ts, const TuDesc& td, const ArmCode* code, size_t count) {
    constexpr uint32_t cmds = 152 + 24 + 24 + 80;
    constexpr uint32_t text = 32 + cmds;
    std::unordered_set<std::string_view> names;
    names.reserve(count);
    struct Branch { uint32_t addr, symbol; };
    std::vector<Branch> branches;
    std::vector<std::string_view> undefined;
    auto spelling = [&](uint32_t token) {
        if (token < td.tok_start || token >= td.tok_start + td.tok_count)
            throw runtime_error("invalid ARM64 token index");
        return std::string_view(ts.d_src + ts.d_off[token], ts.d_len[token]);
    };
    uint32_t size = 0, strings = 1;
    for (size_t i = 0; i < count; ++i) {
        auto& f = code[i];
        auto name = spelling(f.name);
        if (f.count == 0 || f.count > ArmCode::capacity)
            throw runtime_error("unsupported arm64-darwin function or expression at byte " +
                                std::to_string(ts.d_off[f.name] - td.pp_off));
        if (!names.insert(name).second || imports.count(name))
            throw runtime_error("duplicate definition or prototype of " + std::string(name));
        strings += name.size() + 2; // leading underscore and trailing NUL
        size += f.count * 4;
        if (f.callee) {
            auto key = spelling(f.callee);
            auto it = imports.find(key);
            if (it == imports.end() || it->second.arity != f.arity)
                throw runtime_error("no matching extern prototype for " + std::string(key));
            auto& symbol = it->second.symbol;
            if (!symbol) {
                symbol = count + undefined.size();
                undefined.push_back(key);
                strings += key.size() + 2;
            }
            branches.push_back({size - 4, symbol});
        }
    }
    // At most 2^20 functions with 96 instructions each, source < 1 GiB.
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
    for (size_t i = 0; i < count; ++i) {
        auto& f = code[i];
        memcpy(out.data()+text+addr, f.words, f.count*4);
        symbol(spelling(f.name), 0x10f, addr); // N_SECT | N_EXT, section 1
        addr += f.count*4;
    }
    for (auto name : undefined) symbol(name, 1, 0); // N_UNDF | N_EXT
    return out;
}
} // namespace gpucc
