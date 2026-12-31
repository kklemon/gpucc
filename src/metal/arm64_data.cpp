#include "arm64.hpp"
#include "arm64_macho.hpp"
#include <cstring>
#include <cstdlib>
#include <stdexcept>

namespace gpucc {
using std::runtime_error;

// MSL has no double-precision literal conversion. Round source spelling
// directly to the requested format once on the host, then stage its bits.
ArmNumber arm_real(std::string_view spelling) {
    ArmNumber bad{0, ARM_INVALID};
    if (spelling.empty() || spelling.front() == '\'') return bad;
    bool hex = spelling.size() >= 2 && spelling[0] == '0' &&
               (spelling[1] == 'x' || spelling[1] == 'X');
    if (spelling.find_first_of(hex ? "pP" : ".eE") == std::string_view::npos) return bad;
    char suffix = spelling.back();
    bool single = suffix == 'f' || suffix == 'F';
    if (single || suffix == 'l' || suffix == 'L') spelling.remove_suffix(1);
    std::string temp(spelling);
    char* last = nullptr;
    uint64_t value = 0;
    if (single) {
        float f = std::strtof(temp.c_str(), &last);
        memcpy(&value, &f, sizeof(f));
    } else {
        double d = std::strtod(temp.c_str(), &last);
        memcpy(&value, &d, sizeof(d));
    }
    if (last != temp.c_str()+temp.size()) return bad;
    return {value, single ? ARM_FLOAT : ARM_DOUBLE};
}

static uint64_t real_constant(ArmParser& p, uint32_t type) {
    bool negative = p.take(TK_MINUS);
    if (!negative) p.take(TK_PLUS);
    if (p.peek() != TK_FLOAT && p.peek() != PENDING_LITERAL && p.peek() != TK_INT)
        throw runtime_error("expected floating constant");
    uint32_t id = p.pos++;
    auto v = arm_real({p.src+p.off[id], p.len[id]});
    double d;
    if (v.type == ARM_INVALID) {
        auto n = arm_number(p.src+p.off[id], p.len[id]);
        if (n.type == ARM_INVALID) throw runtime_error("invalid floating initializer");
        d = static_cast<double>(n.value);
    } else if (v.type == ARM_DOUBLE) memcpy(&d, &v.value, sizeof(d));
    else {
        float f;
        memcpy(&f, &v.value, sizeof(f));
        d = f;
    }
    if (negative) d = -d;
    uint64_t bits = 0;
    if (type == ARM_FLOAT) {
        float f = static_cast<float>(d);
        memcpy(&bits, &f, sizeof(f));
    } else memcpy(&bits, &d, sizeof(d));
    return bits;
}

// Constant extents and enumerators are part of file-scope type layout.
// Keep their evaluation bounded, with explicit overflow checks before
// converting an element count to a byte span.
static bool integer_expr(ArmParser& p, uint64_t& value, unsigned minimum = 1, unsigned depth = 0) {
    if (depth > 32) return false;
    if (p.take(TK_LPAREN)) {
        if (!integer_expr(p, value, 1, depth+1) || !p.take(TK_RPAREN)) return false;
    } else if (p.peek() == TK_TILDE || p.peek() == TK_MINUS || p.peek() == TK_PLUS) {
        auto sign = p.kind[p.pos++];
        if (!integer_expr(p, value, 9, depth+1)) return false;
        if (sign == TK_TILDE) value = ~value;
        if (sign == TK_MINUS) value = 0-value;
    } else {
        if (p.peek() != TK_INT && p.peek() != TK_CHAR && p.peek() != PENDING_LITERAL) return false;
        uint32_t id = p.pos++;
        auto literal = arm_number(p.src+p.off[id], p.len[id]);
        if (literal.type == ARM_INVALID) return false;
        value = literal.value;
    }
    while (p.precedence(p.peek()) >= minimum) {
        auto op = p.kind[p.pos++];
        uint64_t rhs;
        if (!integer_expr(p, rhs, p.precedence(op)+1, depth+1)) return false;
        switch (op) {
            case TK_PLUS: value += rhs; break;
            case TK_MINUS: value -= rhs; break;
            case TK_STAR: value *= rhs; break;
            case TK_SLASH: if (!rhs) return false; value /= rhs; break;
            case TK_PERCENT: if (!rhs) return false; value %= rhs; break;
            case TK_SHL: if (rhs >= 64) return false; value <<= rhs; break;
            case TK_SHR: if (rhs >= 64) return false; value >>= rhs; break;
            case TK_AMP: value &= rhs; break;
            case TK_PIPE: value |= rhs; break;
            case TK_CARET: value ^= rhs; break;
            default: return false;
        }
    }
    return true;
}

void ArmUnit::enumeration(const TokenStreamSoA& ts, uint32_t first, uint32_t end, bool alias) {
    ArmParser p{ts.d_src, ts.d_kind, ts.d_off, ts.d_len, nullptr};
    p.pos = first+1;
    p.end = end;
    p.take(TK_IDENT);
    auto spelling = [&](uint32_t id) { return std::string_view(p.src+p.off[id], p.len[id]); };
    if (p.take(TK_LBRACE)) {
        std::vector<std::pair<std::string_view,uint32_t>> items;
        uint64_t value = 0;
        do {
            if (p.peek() != TK_IDENT) return;
            auto name = spelling(p.pos++);
            if (p.take(TK_ASSIGN) && !integer_expr(p, value)) return;
            if (value > 0x7fffffffu && value < 0xffffffff80000000ull) return;
            items.emplace_back(name, uint32_t(value++));
        } while (p.take(TK_COMMA) && p.peek() != TK_RBRACE);
        if (!p.take(TK_RBRACE)) return;
        for (auto e : items)
            if (!enumerators.emplace(e).second) throw runtime_error("duplicate ARM64 enumerator");
    }
    if (alias && p.pos+1 == end && p.peek() == TK_IDENT)
        aliases.emplace(spelling(p.pos), ArmAlias{ARM_INT, p.pos});
}

// Only instantiate layouts referenced by the translation unit. Darwin
// system headers contain many opaque and target-specific record types.
uint32_t ArmUnit::record_type(const TokenStreamSoA& ts, uint32_t id) {
    auto key = std::string_view(ts.d_src+ts.d_off[id], ts.d_len[id]);
    bool tagged = id && (ts.d_kind[id-1] == TK_STRUCT || ts.d_kind[id-1] == TK_UNION);
    auto& lookup = tagged ? layouts : alias_records;
    auto decl = lookup.find(key);
    if (decl == lookup.end()) return ARM_INVALID;
    auto& range = sources.at(decl->second);
    if (id < range.end || (tagged && ts.d_kind[id-1] != ts.d_kind[range.first])) return ARM_INVALID;
    auto type = build_layout(ts,range);
    if (!tagged && type != ARM_INVALID) aliases.emplace(key, ArmAlias{type, range.end-1});
    return type;
}

uint32_t ArmUnit::build_layout(const TokenStreamSoA& ts, Tag& range, unsigned depth) {
    if (range.type != ARM_INVALID) return range.type;
    if (depth >= ARM_RECORD_LIMIT) return ARM_INVALID;
    auto prior = opaque.end();
    if (range.open == range.first+2) {
        uint32_t id = range.first+1;
        prior = opaque.find({ts.d_src+ts.d_off[id],ts.d_len[id]});
    }
    if (records.size() >= ARM_RECORD_LIMIT && prior == opaque.end()) return ARM_INVALID;
    bool overlay = ts.d_kind[range.first] == TK_UNION;
    ArmParser p{ts.d_src, ts.d_kind, ts.d_off, ts.d_len, nullptr};
    p.host_aliases = &aliases;
    p.host_tags = &tags;
    p.pos = range.open+1;
    p.end = range.end;
    ArmRecord rec{};
    uint32_t pending[64] = {};
    rec.align = 1;
    uint32_t cursor = 0, extent = 0;
    bool homogeneous = !overlay;
    while (p.peek() != TK_RBRACE) {
        uint32_t base = ARM_INVALID;
        while (arm_qualifier(p.peek())) ++p.pos;
        uint32_t spec = p.pos;
        bool tagged = p.peek() == TK_STRUCT || p.peek() == TK_UNION;
        if (tagged && p.pos+1 < p.end && p.kind[p.pos+1] == TK_LBRACE) {
            auto end = ts.d_match[p.pos+1]+1;
            if (end <= p.pos+1 || end >= p.end) return ARM_INVALID;
            Tag nested{p.pos,p.pos+1,end,range.pack,UINT32_MAX};
            base = build_layout(ts,nested,depth+1);
            p.pos = end;
        } else if (tagged && p.pos+2 < p.end && p.kind[p.pos+1] == TK_IDENT) {
            base = record_type(ts, p.pos+1);
            if (base == ARM_INVALID && p.kind[p.pos+2] == TK_STAR) base = ARM_VOID;
            p.pos += 2;
        } else {
            if (p.peek() == TK_IDENT) record_type(ts, p.pos);
            base = arm_specifier(p);
        }
        if (base == ARM_INVALID) return ARM_INVALID;
        do {
            uint32_t type = arm_pointer(p,base);
            if (type == ARM_INVALID) return ARM_INVALID;
            bool callback = p.take(TK_LPAREN);
            if (callback) {
                if (!p.take(TK_STAR)) return ARM_INVALID;
                if (p.peek() == TK_IDENT) {
                    std::string_view word(p.src+p.off[p.pos], p.len[p.pos]);
                    if (word == "_Nullable" || word == "_Nonnull") ++p.pos;
                }
            }
            auto name = p.peek() == TK_IDENT ? p.pos++ : UINT32_MAX;
            if (callback) {
                if (name == UINT32_MAX || !p.take(TK_RPAREN)) return ARM_INVALID;
                ArmEmitter<ArmFlowCode> signature{p.src,p.kind,p.off,p.len,nullptr};
                signature.host_aliases = &aliases;
                signature.host_tags = &tags;
                signature.pos = p.pos;
                signature.end = p.end;
                signature.proto.result = uint8_t(type);
                if (!signature.parameters(true)) return ARM_INVALID;
                p.pos = signature.pos;
                type = callback_type(signature.proto);
                if (type == ARM_INVALID) {
                    if (callbacks.size() == 16) return ARM_INVALID;
                    type = ARM_CALLBACK+uint32_t(callbacks.size());
                    callbacks.push_back(signature.proto);
                }
            }
            if (type == ARM_VOID) return ARM_INVALID;
            uint32_t size = arm_record(type) ? records[type-ARM_RECORD].size : arm_size(type);
            uint32_t align = arm_record(type) ? records[type-ARM_RECORD].align : size;
            if (!size || !align) return ARM_INVALID;
            if (range.pack && range.pack < align) align = range.pack;
            uint32_t unit = 8*align;
            if (overlay) cursor = 0;
            uint32_t bits = 0, offset = 0;
            if (p.take(TK_LBRACK)) {
                uint64_t elements;
                if (!integer_expr(p, elements) || !p.take(TK_RBRACK) || !elements ||
                    elements > (1u<<20)/size || name == UINT32_MAX) return ARM_INVALID;
                cursor = (cursor+unit-1) & ~(unit-1);
                offset = cursor/8;
                cursor += uint32_t(elements)*size*8;
                bits = ARM_ARRAY_FIELD | uint32_t(elements);
                homogeneous = false;
            } else if (p.take(TK_COLON)) {
                if (size != align || type >= ARM_PTR || arm_fp(type) ||
                    (p.peek() != TK_INT && p.peek() != PENDING_LITERAL)) return ARM_INVALID;
                auto width = arm_number(p.src+p.off[p.pos], p.len[p.pos]);
                ++p.pos;
                if (width.type == ARM_INVALID || width.value > unit ||
                    (!width.value && name != UINT32_MAX)) return ARM_INVALID;
                if (!width.value || cursor%unit + width.value > unit)
                    cursor = (cursor+unit-1) & ~(unit-1);
                offset = cursor/unit*size;
                bits = (uint32_t(width.value) << 8) | (cursor%unit);
                cursor += width.value;
                homogeneous = false;
            } else {
                if (name == UINT32_MAX) return ARM_INVALID;
                cursor = (cursor+unit-1) & ~(unit-1);
                offset = cursor/8;
                cursor += size*8;
            }
            if (cursor > (8u << 20)) return ARM_INVALID;
            extent = std::max(extent, cursor);
            if (name == UINT32_MAX) continue;
            if (rec.count == 64) return ARM_INVALID;
            for (uint32_t i = 0; i < rec.count; ++i)
                if (p.same(name, rec.fields[i].name)) return ARM_INVALID;
            rec.align = std::max(rec.align, align);
            if (!arm_fp(type) || (rec.count && type != rec.fields[0].type)) homogeneous = false;
            if (!callback && base == ARM_VOID && (tagged || p.kind[spec] == TK_IDENT))
                pending[rec.count] = spec + uint32_t(tagged);
            rec.fields[rec.count++] = {name, type, offset, bits};
        } while (p.take(TK_COMMA));
        if (!p.take(TK_SEMI)) return ARM_INVALID;
    }
    if (!rec.count || !p.take(TK_RBRACE) || p.pos != range.end) return ARM_INVALID;
    rec.size = ((extent+7)/8+rec.align-1) & ~(rec.align-1);
    if (rec.size > (1u<<20)) return ARM_INVALID;
    if (homogeneous && rec.count <= 4) rec.hfa = rec.fields[0].type;
    uint32_t index;
    if (prior == opaque.end()) {
        if (records.size() >= ARM_RECORD_LIMIT) return ARM_INVALID;
        index = records.size();
        records.push_back(rec);
    } else {
        index = prior->second;
        records[index] = rec;
    }
    range.type = ARM_RECORD+index;
    for (uint32_t i = 0; i < rec.count; ++i)
        if (pending[i]) incomplete.push_back({index,i,pending[i]});
    auto bind = [&](ArmAliases& names, uint32_t token) {
        std::string_view name(ts.d_src+ts.d_off[token], ts.d_len[token]);
        auto r = names.emplace(name, ArmAlias{range.type, token});
        if (!r.second && r.first->second.type != range.type)
            throw runtime_error("conflicting ARM64 type " + std::string(name));
    };
    if (range.open == range.first+2) bind(tags, range.first+1);
    if (range.alias != UINT32_MAX) bind(aliases, range.alias);
    return range.type;
}

static Bytes string_bytes(const TokenStreamSoA& ts, uint32_t& pos, uint32_t end) {
    Bytes bytes;
    while (pos < end && ts.d_kind[pos] == TK_STR) {
        const char* s = ts.d_src + ts.d_off[pos];
        uint32_t n = ts.d_len[pos++];
        if (n < 2 || s[0] != '"' || s[n-1] != '"') throw runtime_error("expected a narrow string");
        for (uint32_t i = 1; i < n-1;) {
            uint32_t c = arm_byte(s, n-1, i);
            if (c > 255) throw runtime_error("invalid escape in ARM64 string");
            bytes.push_back(uint8_t(c));
        }
    }
    bytes.push_back(0);
    if (bytes.size() >= (1u << 23)) throw runtime_error("ARM64 string too large");
    return bytes;
}

uint32_t ArmUnit::string_literal(const TokenStreamSoA& ts, uint32_t& pos, uint32_t end) {
    uint32_t index = globals.size();
    Global g{};
    g.name = ".str." + std::to_string(index);
    g.bytes = string_bytes(ts, pos, end);
    g.type = ARM_CHAR;
    g.count = g.bytes.size();
    g.section = MachImage::constants;
    g.local = g.initialized = true;
    globals.push_back(std::move(g));
    return index;
}

static uint64_t constant(ArmParser& p) {
    bool negative = p.take(TK_MINUS);
    bool invert = !negative && p.take(TK_TILDE);
    if (!negative && !invert) p.take(TK_PLUS);
    if (p.peek() != TK_INT && p.peek() != TK_CHAR && p.peek() != PENDING_LITERAL)
        throw runtime_error("expected an integer constant in ARM64 initializer");
    uint32_t id = p.pos++;
    auto v = arm_number(p.src+p.off[id], p.len[id]);
    if (v.type == ARM_INVALID) throw runtime_error("invalid integer constant in ARM64 initializer");
    uint64_t value = negative ? 0-v.value : invert ? ~v.value : v.value;
    return v.type == ARM_UINT ? uint32_t(value) : value;
}

// File-scope objects are laid out once per translation unit. Keep references
// as object indices until tentative definitions and imports have been resolved.
void ArmUnit::variable(const TokenStreamSoA& ts, uint32_t start, uint32_t end, bool local, bool ext, bool block) {
    ArmParser p{ts.d_src, ts.d_kind, ts.d_off, ts.d_len, nullptr};
    p.host_aliases = &aliases;
    p.host_tags = &tags;
    for (uint32_t k = start; k < end && ts.d_kind[k] != TK_ASSIGN; ++k) {
        if (ts.d_kind[k] == TK_IDENT) record_type(ts, k);
    }
    p.pos = start;
    p.end = end;
    uint32_t base = arm_specifier(p);
    bool immutable = false;
    for (uint32_t k = start; k < p.pos; ++k) immutable |= p.kind[k] == TK_CONST;
    do {
        Global g{};
        g.local = local;
        g.type = arm_pointer(p, base);
        if (g.type == ARM_INVALID || g.type == ARM_VOID || p.peek() != TK_IDENT)
            throw runtime_error("unsupported ARM64 object declaration at byte " + std::to_string(p.off[start]));
        auto spelling = [&](uint32_t id) { return std::string_view(p.src+p.off[id], p.len[id]); };
        uint32_t id = p.pos++;
        auto key = spelling(id);
        g.name = key;
        if (!block && (symbols.count(key) || aliases.count(key))) throw runtime_error("conflicting declarations of " + g.name);
        if (ext && p.take(TK_ATTRIBUTE)) {
            if (p.pos+2 >= end || p.peek() != TK_LPAREN || p.kind[p.pos+1] != TK_LPAREN ||
                spelling(p.pos+2) != "__swift_attr__" || ts.d_match[p.pos] >= end)
                throw runtime_error("unsupported ARM64 import attribute");
            p.pos = ts.d_match[p.pos]+1;
        }
        bool array = p.take(TK_LBRACK);
        if (array) {
            if (p.peek() != TK_RBRACK) {
                uint64_t count;
                if (!integer_expr(p,count) || !count || count >= ARM_UNKNOWN_COUNT) throw runtime_error("invalid ARM64 array bound");
                g.count = uint32_t(count);
            }
            if (!p.take(TK_RBRACK)) throw runtime_error("expected ] after ARM64 array bound");
        }
        if (array && p.take(TK_LBRACK)) {
            // Intern row layouts. An array row has no named fields, and
            // decays to its element pointer only after the outer subscript.
            uint64_t columns;
            uint32_t size = arm_record(g.type) ? records.at(g.type-ARM_RECORD).size : arm_size(g.type);
            if (!integer_expr(p,columns) || !columns || !size || columns > (1u<<20)/size ||
                !p.take(TK_RBRACK)) throw runtime_error("invalid ARM64 array row");
            uint32_t bits = ARM_ARRAY_FIELD | uint32_t(columns);
            size_t i = 0;
            for (; i < records.size(); ++i) {
                auto& r = records[i];
                if (!r.count && r.fields[0].type == g.type && r.fields[0].bits == bits) break;
            }
            if (i == records.size()) {
                if (i >= ARM_RECORD_LIMIT) throw runtime_error("ARM64 record limit exceeded");
                ArmRecord row{};
                row.size = uint32_t(columns)*size;
                row.align = arm_record(g.type) ? records.at(g.type-ARM_RECORD).align : size;
                row.fields[0] = {0,g.type,0,bits};
                records.push_back(row);
            }
            g.type = ARM_RECORD+uint32_t(i);
        }
        bool record = arm_record(g.type);
        uint32_t stride = record ? records.at(g.type-ARM_RECORD).size : arm_size(g.type);
        g.initialized = p.take(TK_ASSIGN);
        g.section = ext ? MachImage::undefined : MachImage::bss;
        if (g.initialized) {
            g.section = immutable && (g.type < ARM_PTR || record) ? MachImage::constants : MachImage::data;
            auto element_size = [&](uint32_t t) {
                return arm_record(t) ? records.at(t-ARM_RECORD).size : arm_size(t);
            };
            auto scalar = [&](uint32_t type, uint32_t at) {
                uint64_t value = 0;
                if (type >= ARM_PTR && p.take(TK_LPAREN)) {
                    uint32_t cast = arm_pointer(p, arm_specifier(p));
                    if (cast == ARM_INVALID || cast < ARM_PTR || !p.take(TK_RPAREN))
                        throw runtime_error("invalid pointer initializer cast");
                }
                if (arm_fp(type)) {
                    value = real_constant(p, type);
                } else if (arm_callback(type) && (p.peek() == TK_IDENT || p.peek() == TK_AMP)) {
                    p.take(TK_AMP);
                    if (p.peek() != TK_IDENT || callback_type(resolve(ts, p.pos).type) != type)
                        throw runtime_error("incompatible ARM64 callback initializer");
                    g.addresses.push_back({at, ARM_FUNCTION | p.pos++});
                } else if (type >= ARM_PTR && (p.peek() == TK_STR || p.peek() == TK_AMP || p.peek() == TK_IDENT)) {
                    uint32_t target;
                    if (p.peek() == TK_STR) {
                        target = string_literal(ts, p.pos, p.end);
                    } else {
                        bool address = p.take(TK_AMP);
                        if (p.peek() != TK_IDENT) throw runtime_error("invalid address initializer");
                        auto it = global_names.find(spelling(p.pos++));
                        if (it == global_names.end()) throw runtime_error("unknown ARM64 object initializer");
                        target = it->second;
                        if (address && p.take(TK_LBRACK)) {
                            if (!globals[target].count) throw runtime_error("subscript of scalar object");
                            value = constant(p) * element_size(globals[target].type);
                            if (!p.take(TK_RBRACK)) throw runtime_error("missing ] in address initializer");
                        } else if (address == bool(globals[target].count)) {
                            throw runtime_error("expected a scalar address or array name");
                        }
                    }
                    if (p.peek() == TK_PLUS || p.peek() == TK_MINUS)
                        value += constant(p) * element_size(globals[target].type);
                    g.addresses.push_back({at, target});
                } else {
                    if (!integer_expr(p,value)) throw runtime_error("invalid ARM64 constant initializer");
                    if (type == ARM_BOOL) value = value != 0;
                }
                return value;
            };
            auto init = [&](auto& self, uint32_t t, uint32_t at, uint32_t count) -> void {
                if (!count && !arm_record(t)) {
                    auto v = scalar(t,at);
                    memcpy(g.bytes.data()+at,&v,arm_size(t));
                    return;
                }
                if (!p.take(TK_LBRACE)) throw runtime_error("expected aggregate initializer for " + g.name);
                uint32_t i = 0;
                while (p.peek() != TK_RBRACE) {
                    if (count) {
                        if (i >= count) throw runtime_error("excess ARM64 array initializer");
                        self(self,t,at+i*element_size(t),0);
                    } else {
                        auto& rec = records.at(t-ARM_RECORD);
                        if (i >= rec.count) throw runtime_error("excess ARM64 record initializer");
                        auto f = rec.fields[i];
                        if (f.bits && !(f.bits & ARM_ARRAY_FIELD))
                            throw runtime_error("unsupported static bitfield initializer");
                        self(self,f.type,at+f.offset,f.bits & ~ARM_ARRAY_FIELD);
                    }
                    ++i;
                    if (!p.take(TK_COMMA)) break;
                }
                if (!p.take(TK_RBRACE)) throw runtime_error("unterminated aggregate initializer");
            };
            bool braces = (!record || array) && p.take(TK_LBRACE);
            if (record) {
                if (array && !braces) throw runtime_error("expected ARM64 array initializer");
                auto& rec = records[g.type-ARM_RECORD];
                do {
                    size_t at = g.bytes.size();
                    if (!stride || at > (1u<<27)-stride || (g.count && at/stride >= g.count))
                        throw runtime_error("excess initializer for " + g.name);
                    g.bytes.resize(at+stride);
                    if (rec.count) init(init,g.type,uint32_t(at),0);
                    else init(init,rec.fields[0].type,uint32_t(at),rec.fields[0].bits & ~ARM_ARRAY_FIELD);
                } while (array && p.take(TK_COMMA) && p.peek() != TK_RBRACE);
                if (!g.addresses.empty()) g.section = MachImage::data;
            } else if (array && p.peek() == TK_STR && g.type >= ARM_SCHAR && g.type <= ARM_CHAR) {
                g.bytes = string_bytes(ts, p.pos, p.end);
                if (g.count && g.count+1 == g.bytes.size()) g.bytes.pop_back();
                if (braces) p.take(TK_COMMA);
            } else {
                if (array && !braces) throw runtime_error("expected array initializer for " + g.name);
                uint32_t at = 0;
                bool designated = false;
                do {
                    if (array && p.take(TK_LBRACK)) {
                        auto index = constant(p);
                        if (index >= (1u<<23)-1 || (g.count && index >= g.count) ||
                            !p.take(TK_RBRACK) || !p.take(TK_ASSIGN))
                            throw runtime_error("invalid array designator for " + g.name);
                        at = uint32_t(index)*stride;
                        designated = true;
                    }
                    if (designated && !g.addresses.empty()) {
                        // A later initializer may overwrite a pointer.
                        auto& a = g.addresses;
                        a.erase(std::remove_if(a.begin(), a.end(),
                                [&](Global::Address addr) { return addr.offset == at; }), a.end());
                    }
                    uint64_t value = scalar(g.type,at);
                    if (at > (1u<<27)-stride) throw runtime_error("ARM64 initializer too large");
                    if (g.bytes.size() < at+stride) g.bytes.resize(at+stride);
                    memcpy(g.bytes.data()+at, &value, stride);
                    at += stride;
                } while (braces && p.take(TK_COMMA) && p.peek() != TK_RBRACE);
                if (designated) std::sort(g.addresses.begin(), g.addresses.end(),
                    [](Global::Address a, Global::Address b) { return a.offset < b.offset; });
            }
            if (braces && !p.take(TK_RBRACE)) throw runtime_error("unterminated ARM64 initializer");
            if (array && !g.count) g.count = g.bytes.size()/stride;
            if (g.count >= ARM_UNKNOWN_COUNT || g.bytes.size() > uint64_t(g.count ? g.count : 1)*stride)
                throw runtime_error("excess initializer for " + g.name);
        }
        if (array && !g.count && ext) g.count = ARM_UNKNOWN_COUNT;
        if (array && !g.count) throw runtime_error("unsized ARM64 object " + g.name);

        if (block) {
            // Token indices include backend-specific batch padding.
            g.name += ".static." + std::to_string(globals.size());
            uint32_t t = g.type | (g.count ? g.count << 9 : uint32_t(ARM_LVALUE));
            refs.push_back({id, uint32_t(globals.size()), t, end});
            globals.push_back(std::move(g));
            continue;
        }
        auto entry = global_names.emplace(key, uint32_t(globals.size()));
        if (entry.second) globals.push_back(std::move(g));
        else {
            auto& old = globals[entry.first->second];
            if (old.count == ARM_UNKNOWN_COUNT && g.count) old.count = g.count;
            if (g.count == ARM_UNKNOWN_COUNT && old.count) g.count = old.count;
            if (old.type != g.type || old.count != g.count || (old.initialized && g.initialized) ||
                (!ext && old.local != g.local))
                throw runtime_error("conflicting ARM64 objects named " + g.name);
            if (old.section == MachImage::undefined || g.initialized) {
                g.local |= old.local;
                old = std::move(g);
            }
        }
    } while (p.take(TK_COMMA));
    if (!p.take(TK_SEMI) || p.pos != end) throw runtime_error("unsupported ARM64 global initializer");
}
} // namespace gpucc
