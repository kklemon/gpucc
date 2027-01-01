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

void ArmLifetime::merge(ArmLifetime other) {
    auto update = [](uint32_t& field, uint32_t priority) {
        if (priority == UINT32_MAX) return;
        if (field != UINT32_MAX && field != priority)
            throw runtime_error("conflicting ARM64 initializer priorities");
        field = priority;
    };
    update(init,other.init);
    update(fini,other.fini);
}

// The caller distinguishes imports with SDK metadata from definitions
// whose section, visibility and alignment must survive object emission.
uint32_t ArmAttributes::parse(const TokenStreamSoA& ts, uint32_t at, uint32_t end, const ArmUnit& unit) {
    if (at+2 >= end || ts.d_kind[at+1] != TK_LPAREN || ts.d_kind[at+2] != TK_LPAREN ||
        ts.d_match[at+1] >= end || ts.d_match[at+2]+1 != ts.d_match[at+1])
        throw runtime_error("invalid ARM64 attribute list");
    uint32_t close = ts.d_match[at+2], pos = at+3;
    while (pos < close) {
        auto key = spelling(ts,pos++);
        if (key.size() > 4 && key.substr(0,2) == "__" && key.substr(key.size()-2) == "__")
            key = key.substr(2,key.size()-4);
        bool arg = pos < close && ts.d_kind[pos] == TK_LPAREN;
        uint32_t past = arg ? ts.d_match[pos]+1 : pos;
        if (past < pos || past > close) throw runtime_error("invalid ARM64 attribute arguments");
        if (!arg && key == "overloadable") unsupported = overloadable = true;
        else if (!arg && key == "noreturn") terminal = true;
        else if (!arg && key == "weak") descriptor |= 0x80; // N_WEAK_DEF
        else if (!arg && (key == "used" || key == "retain")) descriptor |= 0x20; // N_NO_DEAD_STRIP
        else if (key == "constructor" || key == "destructor") {
            uint32_t priority = 65535;
            if (arg) {
                if (past != pos+3) throw runtime_error("expected ARM64 initializer priority");
                auto num = arm_number(ts.d_src+ts.d_off[pos+1],ts.d_len[pos+1]);
                if (num.type == ARM_INVALID || num.value > 65535)
                    throw runtime_error("invalid ARM64 initializer priority");
                priority = uint32_t(num.value);
            }
            ArmLifetime hook;
            (key == "constructor" ? hook.init : hook.fini) = priority;
            lifetime.merge(hook);
        } else if (key == "aligned") {
            uint64_t n = 16;
            if (arg) {
                ArmParser q{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
                q.host_aliases = &unit.aliases;
                q.host_tags = &unit.tags;
                q.file_objects = &ts;
                q.plain_char = unit.plain_char;
                q.pos = pos+1;
                q.end = past-1;
                if (!unit.integer_expr(q,n) || q.pos != q.end)
                    throw runtime_error("expected constant ARM64 alignment at byte " + std::to_string(ts.d_off[at]));
            }
            if (!n || (n & (n-1)) || n > (1u<<20)) throw runtime_error("invalid ARM64 alignment");
            align = std::max(align,uint32_t(n));
        } else if (key == "section" || key == "alias") {
            if (!arg || past != pos+3 || ts.d_kind[pos+1] != TK_STR)
                throw runtime_error("expected Mach-O attribute name");
            auto value = spelling(ts,pos+1);
            if (value.size() <= 2 || value.front() != '"' || value.back() != '"')
                throw runtime_error("invalid Mach-O attribute name");
            auto& field = key == "section" ? section : alias;
            value = value.substr(1,value.size()-2);
            if (!field.empty() && field != value) throw runtime_error("conflicting ARM64 attributes");
            field = value;
        } else if (key == "visibility" && arg && past == pos+3 && spelling(ts,pos+1) == "\"hidden\"") {
            hidden = true;
        } else if (key == "visibility" && arg && past == pos+3 && spelling(ts,pos+1) == "\"default\"") {
            hidden = false;
        } else if (key != "no_sanitize" && key != "malloc" && key != "deprecated" &&
                   key != "swift_newtype" && key != "swift_wrapper" && key != "objc_boxable" && key != "nothrow" && key != "swift_attr" && key != "swift_private" && key != "objc_bridge" &&
                   key != "objc_bridge_related" && key != "objc_bridge_mutable" && key != "availability" && key != "swift_name" &&
                   key != "gnu_inline" && key != "no_instrument_function" && key != "artificial" &&
                   key != "pure" && key != "const" && key != "nodebug" &&
                   key != "stdcall" && key != "unused" && key != "noinline" && key != "always_inline" &&
                   key != "no_sanitize_thread" && key != "cold" && key != "hot" && key != "format" &&
                   key != "warn_unused_result" && key != "nonnull") unsupported = true;
        pos = past;
        if (pos < close && ts.d_kind[pos++] != TK_COMMA) throw runtime_error("invalid ARM64 attribute");
    }
    return close+2;
}

static bool tag_only(const TokenStreamSoA& ts, uint32_t first, uint32_t end) {
    uint32_t i = first+1;
    if (i < end && ts.d_kind[i] == TK_IDENT) ++i;
    if (ts.d_kind[first] == TK_ENUM && i < end && ts.d_kind[i] == TK_COLON) {
        ++i;
        if (i < end && ts.d_kind[i] == TK_UNSIGNED) ++i;
        if (i >= end || ts.d_kind[i++] != TK_INT_KW) return false;
    }
    if (i < end && ts.d_kind[i] == TK_LBRACE) i = ts.d_match[i]+1;
    while (i+1 < end && ts.d_kind[i] == TK_ATTRIBUTE && ts.d_kind[i+1] == TK_LPAREN)
        i = ts.d_match[i+1]+1;
    return i == end;
}

uint32_t ArmUnit::callback_type(const ArmPrototype& type) const {
    for (size_t i = 0; i < callbacks.size(); ++i) {
        auto& other = callbacks[i];
        if (other.arity == type.arity && other.result == type.result && other.variadic == type.variadic &&
            !memcmp(other.args, type.args, type.arity*sizeof(type.args[0]))) return ARM_CALLBACK + uint32_t(i);
    }
    return ARM_INVALID;
}

uint32_t ArmUnit::intern_callback(const ArmPrototype& prototype) {
    uint32_t t = callback_type(prototype);
    if (t != ARM_INVALID) return t;
    if (callbacks.size() >= ARM_CALLBACK_LIMIT) throw runtime_error("ARM64 callback type limit exceeded");
    callbacks.push_back(prototype);
    return ARM_CALLBACK+uint32_t(callbacks.size()-1);
}

// Nested parameter lists are part of a file-scope signature. Intern each
// callback separately so definitions, record fields and prototypes agree.
// For a definition, record the bounds of the inner declarators only.
bool ArmUnit::callback_parameters(ArmEmitter<ArmFlowCode>& p, ArmPrototype& sig, unsigned depth, bool bind) {
    if (depth > 16 || !p.take(TK_LPAREN)) return false;
    if (p.peek() == TK_RPAREN && !bind) sig.variadic = ARM_UNPROTOTYPED;
    else if (p.peek() == TK_VOID && p.pos+1 < p.end && p.kind[p.pos+1] == TK_RPAREN) ++p.pos;
    else if (p.peek() != TK_RPAREN) do {
        if (sig.arity && p.take(TK_ELLIPSIS)) { sig.variadic = 1; break; }
        p.take(TK_REGISTER);
        if (!p.parameter_attributes()) return false;
        auto t = arm_pointer(p,arm_specifier(p));
        if (sig.arity == 32 || t == ARM_INVALID) return false;
        if (!bind && p.peek() == TK_LPAREN && p.pos+1 < p.end &&
            (p.kind[p.pos+1] == TK_RPAREN || arm_type_start(p.kind[p.pos+1]))) {
            // An abstract function parameter adjusts to a function pointer.
            ArmPrototype arg{};
            arg.result = uint16_t(t);
            if (!callback_parameters(p,arg,depth+1)) return false;
            t = intern_callback(arg);
        } else if (p.peek() == TK_LPAREN) {
            uint32_t open = p.pos, id;
            bool grouped = open+1 < p.end && p.kind[open+1] == TK_LPAREN;
            if (grouped) ++p.pos;
            t = callback_object(p,t,id,depth+1);
            if ((grouped && !p.take(TK_RPAREN)) || t == ARM_INVALID || (bind && id == UINT32_MAX)) return false;
            if (bind) refs.push_back({open,ARM_ALIAS,t,p.pos});
        } else {
            if (t == ARM_VOID) return false;
            if (arm_record(t) && !records.at(t-ARM_RECORD).count) {
                auto row = fields[records[t-ARM_RECORD].first_field];
                if (!row.bits || !arm_deeper(row.type)) return false;
                t = arm_pointer_to(row.type);
            }
            if (!p.take(TK_IDENT) && bind) return false;
            if (p.take(TK_LBRACK)) {
                if (!bind && p.peek() == TK_STAR && p.pos+1 < p.end && p.kind[p.pos+1] == TK_RBRACK)
                    p.pos += 2;
                else if (!p.parameter_bound()) return false;
                if (!arm_deeper(t)) return false;
                if (p.peek() == TK_LBRACK) {
                    ArmParser row{p.src,p.kind,p.off,p.len,nullptr};
                    row.plain_char = p.plain_char;
                    row.host_aliases = &aliases;
                    row.host_tags = &tags;
                    row.pos = p.pos+1;
                    row.end = p.end;
                    t = row_type(row,t,0,false,true);
                    if (t == ARM_INVALID) return false;
                    if (bind) refs.push_back({p.pos,ARM_ALIAS,t,row.pos});
                    p.pos = row.pos;
                }
                t = arm_pointer_to(t);
            }
        }
        sig.args[sig.arity++] = uint16_t(t);
    } while (p.take(TK_COMMA));
    return p.take(TK_RPAREN);
}

// Handles (*name)(args), (**name)(args) and (*(*name)(args))(args).
uint32_t ArmUnit::callback_object(ArmEmitter<ArmFlowCode>& p, uint32_t result, uint32_t& id, unsigned depth, uint32_t* array,
                                  const TokenStreamSoA* field) {
    id = UINT32_MAX;
    if (!p.take(TK_LPAREN) || !p.parameter_attributes(true) || !p.take(TK_STAR)) return ARM_INVALID;
    bool factory = p.take(TK_LPAREN);
    if (factory && !p.take(TK_STAR)) return ARM_INVALID;
    uint32_t extra = 0;
    for (;;) {
        while (arm_qualifier(p.peek())) ++p.pos;
        if (!p.take(TK_STAR)) break;
        ++extra;
    }
    if (p.peek() == TK_IDENT) {
        std::string_view word(p.src+p.off[p.pos],p.len[p.pos]);
        if (word == "_Nullable" || word == "_Nonnull") ++p.pos;
    }
    id = p.peek() == TK_IDENT ? p.pos++ : UINT32_MAX;
    // In a parameter like T (*rows[H][W])[N], only H disappears.
    // Apply W to the completed pointer type before parameter adjustment.
    bool parameter_array = depth && p.take(TK_LBRACK);
    uint32_t inner = 0, past = 0;
    if (parameter_array) {
        if (!p.parameter_bound()) return ARM_INVALID;
        inner = p.pos;
        while (p.take(TK_LBRACK)) if (!p.parameter_bound()) return ARM_INVALID;
        past = p.pos;
    }
    auto adjusted = [&](uint32_t type) -> uint32_t {
        if (!parameter_array) return type;
        if (inner < past) {
            ArmParser row{p.src,p.kind,p.off,p.len,nullptr};
            row.plain_char = p.plain_char;
            row.host_aliases = &aliases;
            row.host_tags = &tags;
            row.pos = inner+1;
            row.end = past;
            type = row_type(row,type);
            if (type == ARM_INVALID || row.pos != past) return ARM_INVALID;
        }
        return arm_deeper(type) ? arm_pointer_to(type) : uint32_t(ARM_INVALID);
    };
    if (field) {
        while (p.peek() == TK_LBRACK) {
            auto close = field->d_match[p.pos];
            if (close <= p.pos || close >= p.end) return ARM_INVALID;
            p.pos = close+1;
        }
    }
    if (array && p.take(TK_LBRACK)) {
        *array = ARM_UNKNOWN_COUNT;
        if (p.peek() != TK_RBRACK) {
            ArmParser bound{p.src,p.kind,p.off,p.len,nullptr};
            bound.plain_char = plain_char;
            bound.host_aliases = &aliases;
            bound.host_tags = &tags;
            bound.pos = p.pos;
            bound.end = p.end;
            uint64_t count;
            if (!integer_expr(bound,count) || !count || count >= ARM_UNKNOWN_COUNT) return ARM_INVALID;
            *array = uint32_t(count);
            p.pos = bound.pos;
        }
        if (!p.take(TK_RBRACK)) return ARM_INVALID;
    }
    ArmPrototype sig{};
    sig.result = uint16_t(result);
    if (!p.take(TK_RPAREN)) return ARM_INVALID;
    if (!factory && (field || depth) && p.peek() != TK_LPAREN && p.peek() != TK_LBRACK) {
        for (uint32_t i = 0; i <= extra; ++i) {
            if (!arm_deeper(result)) return ARM_INVALID;
            result = arm_pointer_to(result);
        }
        return adjusted(result);
    }
    if (!factory && p.take(TK_LBRACK)) {
        // A grouped pointer can point to a fixed row instead of a
        // function. Intern that row for parameter and field declarators.
        ArmParser row{p.src,p.kind,p.off,p.len,nullptr};
        row.plain_char = p.plain_char;
        row.host_aliases = &aliases;
        row.host_tags = &tags;
        row.pos = p.pos;
        row.end = p.end;
        uint32_t type = row_type(row,result,0,true);
        if (type == ARM_INVALID) return ARM_INVALID;
        p.pos = row.pos;
        for (uint32_t i = 0; i <= extra; ++i) {
            if (!arm_deeper(type)) return ARM_INVALID;
            type = arm_pointer_to(type);
        }
        return adjusted(type);
    }
    if (!callback_parameters(p,sig,depth)) return ARM_INVALID;
    if (factory) {
        ArmPrototype inner{};
        inner.result = uint16_t(result);
        if (!p.take(TK_RPAREN) || !callback_parameters(p,inner,depth)) return ARM_INVALID;
        sig.result = uint16_t(intern_callback(inner));
    }
    uint32_t t = intern_callback(sig);
    for (; extra; --extra) {
        if (!arm_deeper(t)) return ARM_INVALID;
        t = arm_pointer_to(t);
    }
    return adjusted(t);
}

bool ArmUnit::callback_prototype(ArmEmitter<ArmFlowCode>& p, uint32_t base, bool bind) {
    auto result = arm_pointer(p,base);
    uint32_t open = p.pos;
    bool factory = p.take(TK_LPAREN);
    if (result == ARM_INVALID || (factory && !p.take(TK_STAR)) || p.peek() != TK_IDENT)
        return false;
    p.name = p.pos++;
    ArmPrototype outer{};
    outer.result = uint16_t(result);
    if (!callback_parameters(p,outer,0,bind)) return false;
    if (factory) {
        ArmPrototype inner{};
        inner.result = uint16_t(result);
        if (!p.take(TK_RPAREN) || !callback_parameters(p,inner,0)) return false;
        outer.result = uint16_t(intern_callback(inner));
        if (bind) refs.push_back({open,ARM_ALIAS,outer.result,p.pos});
    }
    p.proto = outer;
    return true;
}

static bool mode_ti(const TokenStreamSoA& ts, uint32_t pos, uint32_t end) {
    return pos+8 < end && ts.d_kind[pos] == TK_ATTRIBUTE &&
           ts.d_match[pos+1] == pos+8 && ts.d_match[pos+2] == pos+7 && ts.d_match[pos+4] == pos+6 &&
           (spelling(ts,pos+3) == "mode" || spelling(ts,pos+3) == "__mode__") &&
           (spelling(ts,pos+5) == "TI" || spelling(ts,pos+5) == "__TI__");
}

// A type declaration alone emits no storage. Retain supported aliases and
// reject any use of an unrepresented type when its declarator is needed.
void ArmUnit::type_alias(const TokenStreamSoA& ts, uint32_t start, uint32_t end) {
    ArmEmitter<ArmFlowCode> p{ts.d_src, ts.d_kind, ts.d_off, ts.d_len, nullptr};
    p.plain_char = plain_char;
    p.host_aliases = &aliases;
    p.host_tags = &tags;
    p.pos = start;
    p.end = end;
    ArmAttributes attrs;
    uint32_t lanes = 0, bytes = 0;
    auto vector_attr = [&](uint32_t pos) {
        if (pos+8 >= end || ts.d_kind[pos] != TK_ATTRIBUTE || ts.d_kind[pos+1] != TK_LPAREN ||
            ts.d_kind[pos+2] != TK_LPAREN || ts.d_kind[pos+4] != TK_LPAREN) return false;
        auto name = spelling(ts,pos+3);
        bool size = name == "vector_size" || name == "__vector_size__";
        if (!size && name != "neon_vector_type" && name != "ext_vector_type") return false;
        auto close = ts.d_match[pos+4];
        if (bytes || lanes || close <= pos+5 || close+2 >= end || ts.d_match[pos+1] != close+2 ||
            ts.d_match[pos+2] != close+1) return false;
        ArmParser bound{p.src,p.kind,p.off,p.len,nullptr};
        bound.pos = pos+5;
        bound.end = close;
        bound.host_aliases = &aliases;
        bound.host_tags = &tags;
        bound.plain_char = plain_char;
        uint64_t n;
        if (!integer_expr(bound,n) || bound.pos != close || !n || n > 16) return false;
        if (size) bytes = uint32_t(n);
        else lanes = uint32_t(n);
        return true;
    };
    while (arm_qualifier(p.peek())) ++p.pos;
    while (p.peek() == TK_ATTRIBUTE) {
        if (vector_attr(p.pos)) {
            p.pos = ts.d_match[p.pos+1]+1;
            continue;
        }
        p.pos = attrs.parse(ts,p.pos,p.end,*this);
        if (attrs.unsupported || !attrs.section.empty() ||
            !attrs.alias.empty() || attrs.descriptor) return;
    }
    while (arm_qualifier(p.peek())) ++p.pos;
    // Darwin uses bridge annotations between a tag keyword and its
    // opaque name. Retain the tag identity for later pointer typedefs.
    if ((p.peek() == TK_STRUCT || p.peek() == TK_UNION) && p.pos+1 < end &&
        ts.d_kind[p.pos+1] == TK_ATTRIBUTE) {
        ++p.pos;
        while (p.peek() == TK_ATTRIBUTE) p.pos = attrs.parse(ts,p.pos,p.end,*this);
        if (attrs.unsupported || attrs.descriptor || attrs.align || p.peek() != TK_IDENT ||
            p.pos+1 >= end || (ts.d_kind[p.pos+1] != TK_STAR && ts.d_kind[p.pos+1] != TK_IDENT)) return;
        auto key = spelling(ts,p.pos);
        auto existing = layouts.find(key);
        if (existing != layouts.end()) build_layout(ts,sources.at(existing->second));
        else reserve_tag(ts,p.pos);
        auto t = tags.find(key);
        if (t == tags.end()) return;
        ++p.pos;
        alias_declarators(ts,p,t->second.type,start,attrs,false);
        return;
    }
    // Some large SDKs follow each standalone tag definition with a
    // separate typedef. Keep the same lazy lookup as an inline typedef.
    if (p.pos == start && start+4 == end && (p.peek() == TK_STRUCT || p.peek() == TK_UNION) &&
        p.kind[start+1] == TK_IDENT && p.kind[start+2] == TK_IDENT) {
        auto it = layouts.find(spelling(ts,start+1));
        auto key = spelling(ts,start+2);
        if (it != layouts.end() && ts.d_kind[it->second] == p.peek() && !aliases.count(key)) {
            auto entry = alias_records.emplace(key,it->second);
            if (!entry.second && entry.first->second != it->second)
                throw runtime_error("conflicting ARM64 record typedef");
            return;
        }
    }
    // Resolve tags nested in type names, including _Atomic(struct T *).
    // Otherwise the shared parser treats the pointer as opaque void *.
    for (uint32_t k = start; k < end; ++k) {
        if (ts.d_kind[k] != TK_IDENT) continue;
        if (k > start && (ts.d_kind[k-1] == TK_STRUCT || ts.d_kind[k-1] == TK_UNION)) {
            if (record_type(ts,k) == ARM_INVALID && k+1 < end && ts.d_kind[k+1] == TK_STAR &&
                !layouts.count(spelling(ts,k))) reserve_tag(ts,k);
        } else if (alias_records.count(spelling(ts,k))) record_type(ts,k);
    }
    if ((p.peek() == TK_STRUCT || p.peek() == TK_UNION) && start+2 < end &&
        ts.d_kind[start+1] == TK_IDENT) {
        uint32_t type = record_type(ts, start+1);
        // Reserve an identity before the tag body is visible. Earlier
        // function signatures keep the same index when it is completed.
        bool pointer = ts.d_kind[start+2] == TK_STAR;
        uint32_t name = start+2+uint32_t(pointer);
        if (type == ARM_INVALID && pointer && name < end && ts.d_kind[name] == TK_LPAREN &&
            !layouts.count(spelling(ts,start+1))) reserve_tag(ts,start+1);
        if (type == ARM_INVALID && name+2 == end && ts.d_kind[name] == TK_IDENT) {
            auto key = spelling(ts,start+1);
            if (records.size() == ARM_RECORD_LIMIT && !opaque.count(key)) return;
            auto slot = opaque.emplace(key,uint32_t(records.size()));
            if (slot.second) records.emplace_back();
            type = ARM_RECORD+slot.first->second;
            tags.emplace(key,ArmAlias{type,start+1});
            if (pointer) type = arm_pointer_to(type);
            aliases.emplace(spelling(ts,name), ArmAlias{type,name});
            return;
        }
    }
    uint32_t spec = p.pos;
    uint32_t base = arm_specifier(p);
    if (base == ARM_INVALID) return;
    bool trailing = p.peek() == TK_IDENT && p.pos+1 < p.end && vector_attr(p.pos+1);
    if (vector_attr(p.pos)) p.pos = ts.d_match[p.pos+1]+1;
    if (lanes || bytes) {
        if (base >= ARM_PTR || base == ARM_VOID || base == ARM_BOOL || attrs.align) return;
        uint32_t width = arm_size(base);
        if (lanes) bytes = width*lanes;
        if (bytes != 8 && bytes != 16) return;
        lanes = bytes/width;
        uint32_t hfa = bytes == 16 ? ARM_QREG : ARM_DREG;
        auto intern = [&](uint32_t element, uint32_t mask) {
            for (uint32_t index = 0; index < records.size(); ++index) {
                const auto& r = records[index];
                if (r.vector_mask && r.hfa == hfa && fields[r.first_field].type == element)
                    return ARM_RECORD+index;
            }
            if (records.size() == ARM_RECORD_LIMIT) throw runtime_error("ARM64 vector layout limit exceeded");
            uint32_t t = ARM_RECORD+uint32_t(records.size());
            ArmRecord vector{};
            vector.align = vector.size = bytes;
            vector.hfa = hfa;
            vector.count = lanes;
            vector.vector_mask = mask ? mask : t;
            // Use the specifier token as an unmatchable field name.
            vector.first_field = fields.size();
            for (uint32_t i = 0; i < lanes; ++i) fields.push_back({start,element,i*width,0});
            records.push_back(vector);
            return t;
        };
        uint32_t signed_type = width == 1 ? ARM_SCHAR : width == 2 ? ARM_SHORT :
                               width == 4 ? ARM_INT : base == ARM_LONG || base == ARM_ULONG ? ARM_LONG : ARM_LLONG;
        base = intern(base,intern(signed_type,0));
    }
    alias_declarators(ts,p,base,spec,attrs,trailing);
}

// The same declaration can introduce aliases for the record itself,
// pointers to it, fixed arrays and callbacks using it as the result.
void ArmUnit::alias_declarators(const TokenStreamSoA& ts, ArmEmitter<ArmFlowCode>& p,
                                uint32_t base, uint32_t spec, const ArmAttributes& attrs, bool trailing) {
    do {
        uint32_t t = (base & ARM_FN_TYPE) && p.peek() == TK_IDENT ? base : arm_pointer(p,base);
        bool grouped = p.take(TK_LPAREN);
        bool pointer = grouped && p.take(TK_STAR);
        if (p.peek() != TK_IDENT || t == ARM_INVALID) return;
        uint32_t name = p.pos++;
        if (trailing) {
            p.pos = ts.d_match[p.pos+1]+1;
            if (p.peek() != TK_SEMI) return;
        }
        // In typedef R (*Table[N])(args), build the callback type
        // before applying the array suffix inside the parentheses.
        uint32_t array = 0;
        if (pointer && p.peek() == TK_LBRACK) {
            array = p.pos+1;
            if (ts.d_match[p.pos] <= p.pos || ts.d_match[p.pos] >= p.end) return;
            p.pos = ts.d_match[p.pos]+1;
        }
        if (grouped && !p.take(TK_RPAREN)) return;
        bool row_pointer = pointer && p.peek() == TK_LBRACK;
        if (p.peek() == TK_LPAREN) {
            ArmPrototype sig{};
            sig.result = uint16_t(t);
            if (!callback_parameters(p,sig,0)) return;
            t = intern_callback(sig);
            if (!pointer) t |= ARM_FN_TYPE;
            if (array) {
                ArmParser bounds{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
                bounds.plain_char = plain_char;
                bounds.host_aliases = &aliases;
                bounds.host_tags = &tags;
                bounds.pos = array;
                bounds.end = ts.d_match[array-1]+1;
                t = row_type(bounds,t,0,true);
                if (t == ARM_INVALID || bounds.pos != bounds.end) return;
            }
        } else if (array) return;
        else if (pointer && !row_pointer) {
            if (!arm_deeper(t)) return;
            t = arm_pointer_to(t);
        }
        if (p.take(TK_LBRACK)) {
            ArmParser bounds{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
            bounds.plain_char = plain_char;
            bounds.host_aliases = &aliases;
            bounds.host_tags = &tags;
            bounds.pos = p.pos;
            bounds.end = p.end;
            t = row_type(bounds,t,0,row_pointer);
            if (t == ARM_INVALID) return;
            if (row_pointer) t = arm_pointer_to(t);
            p.pos = bounds.pos;
        }
        if (mode_ti(ts,p.pos,p.end)) {
            if (t >= ARM_VOID || t == ARM_BOOL) return;
            t = (t & 1) ? ARM_U128 : ARM_I128;
            p.pos += 9;
        }
        auto item = attrs;
        while (p.peek() == TK_ATTRIBUTE) {
            p.pos = item.parse(ts,p.pos,p.end,*this);
            if (item.unsupported || item.descriptor || !item.section.empty() || !item.alias.empty()) return;
        }
        if (p.peek() != TK_COMMA && p.peek() != TK_SEMI) return;
        auto key = spelling(ts, name);
        auto alignment = item.align ? item.align : p.specified_align(spec,t);
        auto result = aliases.emplace(key, ArmAlias{t, name,alignment});
        if ((!result.second && result.first->second.type != t) || symbols.count(key) || global_names.count(key))
            throw runtime_error("conflicting ARM64 typedef " + std::string(key));
    } while (p.take(TK_COMMA));
}

// Reserve identity for forward signatures and references from callback
// fields inside the tag's own body. Fill this slot when layout completes.
void ArmUnit::reserve_tag(const TokenStreamSoA& ts, uint32_t id) {
    auto key = spelling(ts,id);
    if (tags.count(key)) return;
    if (records.size() == ARM_RECORD_LIMIT) throw runtime_error("ARM64 tag limit exceeded");
    uint32_t index = records.size();
    opaque.emplace(key,index);
    records.emplace_back();
    tags.emplace(key,ArmAlias{ARM_RECORD+index,id});
}

// Parse prototype types with the same rules that lanes use for definitions.
void ArmUnit::declare(const TokenStreamSoA& ts, uint32_t start, uint32_t end, uint32_t symbol, bool local, bool hidden, bool terminal) {
    ArmEmitter<ArmFlowCode> p{ts.d_src, ts.d_kind, ts.d_off, ts.d_len, nullptr};
    p.plain_char = plain_char;
    p.host_aliases = &aliases;
    p.host_tags = &tags;
    p.pos = start;
    p.end = end;
    bool prototype = symbol == UINT32_MAX;
    if (prototype && start+2 < end && (ts.d_kind[start] == TK_STRUCT || ts.d_kind[start] == TK_UNION) &&
        ts.d_kind[start+1] == TK_IDENT && ts.d_kind[start+2] == TK_STAR && !layouts.count(spelling(ts,start+1)))
        reserve_tag(ts,start+1);
    if (prototype && !sources.empty()) {
        for (uint32_t i = start; i+1 < end; ++i) {
            if ((ts.d_kind[i] == TK_STRUCT || ts.d_kind[i] == TK_UNION) && ts.d_kind[i+1] == TK_IDENT) {
                if (record_type(ts,i+1) == ARM_INVALID && i+2 < end && ts.d_kind[i+2] == TK_STAR &&
                    !layouts.count(spelling(ts,i+1))) reserve_tag(ts,i+1);
            } else if (ts.d_kind[i] == TK_IDENT && alias_records.count(spelling(ts,i)))
                record_type(ts, i);
        }
    }
    p.layouts = records.data();
    p.fields = fields.data();
    uint32_t base = arm_specifier(p);
    if (base == ARM_INVALID) {
        if (prototype) return;
        throw runtime_error("invalid ARM64 return type at byte " + std::to_string(ts.d_off[start]));
    }
    do {
        uint32_t first = p.pos;
        if (!p.function_type(prototype, base)) {
            p.pos = first;
            if (!callback_prototype(p,base,!prototype)) {
                if (prototype) return;
                throw runtime_error("unsupported ARM64 function signature at byte " + std::to_string(ts.d_off[p.pos]));
            }
        }
        // A declaration involving an asm label or calling convention
        // requires a corresponding target-specific lowering.
        if (p.old_style)
            for (uint32_t i = 0; i < p.nargs; ++i) p.proto.args[i] = arm_default_argument(p.proto.args[i]);
        p.proto.terminal = terminal;
        if (prototype) {
            while (p.peek() == TK_ASM || p.peek() == TK_ATTRIBUTE) {
                if (p.take(TK_ASM)) {
                    // SDK prototypes often spell the default external name
                    // explicitly, split across adjacent string tokens.
                    if (!p.take(TK_LPAREN)) return;
                    std::string name;
                    while (p.peek() == TK_STR) {
                        auto part = spelling(ts, p.pos++);
                        if (part.size() < 2) return;
                        name += part.substr(1, part.size()-2);
                    }
                    if (!p.take(TK_RPAREN) || name != "_" + std::string(spelling(ts, p.name))) return;
                    continue;
                }
                ++p.pos;
                if (p.peek() != TK_LPAREN || ts.d_match[p.pos] >= end) return;
                for (uint32_t k = p.pos; k < ts.d_match[p.pos]; ++k) {
                    if (ts.d_kind[k] != TK_IDENT) continue;
                    auto attr = spelling(ts, k);
                    if (attr == "noreturn" || attr == "__noreturn__") p.proto.terminal = true;
                    if (attr == "pcs" || attr == "swiftcall" || attr == "ms_abi" ||
                        attr == "aarch64_vector_pcs") return;
                }
                p.pos = ts.d_match[p.pos]+1;
            }
        }
        auto name = p.name;
        auto key = spelling(ts, name);
        if (global_names.count(key) || aliases.count(key)) throw runtime_error("conflicting declarations of " + std::string(key));
        auto entry = symbols.emplace(key, ArmSignature{p.proto, name, symbol, local, hidden});
        if (!entry.second) {
            auto& old = entry.first->second;
            bool compatible = old.type.variadic == ARM_UNPROTOTYPED ? arm_default_signature(p.proto) :
                              p.proto.variadic == ARM_UNPROTOTYPED ? arm_default_signature(old.type) :
                              p.proto.arity == old.type.arity && p.proto.variadic == old.type.variadic &&
                              !memcmp(p.proto.args,old.type.args,p.proto.arity*sizeof(p.proto.args[0]));
            if ((local && !old.local && old.declared < name) || p.proto.result != old.type.result ||
                !compatible || (!prototype && old.symbol != UINT32_MAX))
                throw runtime_error("conflicting ARM64 declaration or definition of " + std::string(key));
            if (old.type.variadic == ARM_UNPROTOTYPED) {
                p.proto.terminal |= old.type.terminal;
                old.type = p.proto;
            }
            old.hidden |= hidden;
            old.type.terminal |= p.proto.terminal;
            old.declared = std::min(old.declared, name);
            if (!prototype) old.symbol = symbol;
        }
    } while (prototype && p.take(TK_COMMA));
    if (!p.take(prototype ? TK_SEMI : TK_LBRACE) || (prototype && p.pos != end))
        throw runtime_error("unsupported ARM64 function declaration at byte " + std::to_string(ts.d_off[start]));
}

// Darwin's fortified headers declare the checked libc entry points, then
// call them using the corresponding builtin spelling. Preserve the check.
// Builtins are tagged in the normal call signature stream. Keep recognition
// on the host and infer operand types and addresses in the function parser.
static uint16_t special_builtin(std::string_view key) {
    if (key.size() < 8 || key[0] != '_' || key[1] != '_') return 0;
    if (key.substr(0,10) == "__builtin_") {
        if (key == "__builtin_assume") return ARM_ASSUME;
        if (key == "__builtin_os_log_format") return ARM_LOG_FORMAT;
        if (key == "__builtin_os_log_format_buffer_size") return ARM_LOG_SIZE;
        if (key == "__builtin_infl" || key == "__builtin_huge_vall") return ARM_INFL;
        if (key == "__builtin_fabsf") return ARM_FABSF;
        if (key == "__builtin_fabs" || key == "__builtin_fabsl") return ARM_FABS;
        if (key == "__builtin_parity") return ARM_PARITY;
        if (key == "__builtin_parityl" || key == "__builtin_parityll") return ARM_PARITY64;
        if (key == "__builtin_rotateleft32") return ARM_ROL32;
        if (key == "__builtin_rotateleft64") return ARM_ROL64;
        if (key == "__builtin_rotateright32") return ARM_ROR32;
        if (key == "__builtin_rotateright64") return ARM_ROR64;
        return 0;
    }
    bool legacy = key.substr(0,7) == "__sync_";
    bool c11 = key.substr(0,13) == "__c11_atomic_";
    if (!legacy && !c11 && key.substr(0,9) != "__atomic_") return 0;
    key.remove_prefix(legacy ? 7 : c11 ? 13 : 9);
    uint16_t flags = ARM_ATOMIC | (legacy ? ARM_SYNC : c11 ? ARM_C11 : 0);
    if (c11) {
        if (key == "is_lock_free") return ARM_LOCK_FREE;
        if (key == "init") return flags | ARM_INIT | ARM_STORE;
        if (key == "load") return flags | ARM_LOAD;
        if (key == "store") return flags | ARM_STORE;
        if (key == "exchange") return flags | ARM_SWAP;
        if (key == "compare_exchange_strong" || key == "compare_exchange_weak") return flags | ARM_CAS;
    }
    if (legacy) {
        if (key == "synchronize") return flags | ARM_FENCE;
        if (key == "lock_test_and_set") return flags | ARM_SWAP;
        if (key == "lock_release") return flags | ARM_CLEAR;
        if (key == "bool_compare_and_swap") return flags | ARM_CAS;
        if (key == "val_compare_and_swap") return flags | ARM_CAS_VALUE;
    } else {
        if (key == "load_n") return flags | ARM_LOAD;
        if (key == "store_n") return flags | ARM_STORE;
        if (key == "exchange_n") return flags | ARM_SWAP;
        if (key == "compare_exchange_n") return flags | ARM_CAS;
        if (key == "test_and_set") return flags | ARM_TEST_SET;
        if (key == "clear") return flags | ARM_CLEAR;
        if (key == "thread_fence") return flags | ARM_FENCE;
        if (key == "signal_fence") return flags | ARM_SIGNAL_FENCE;
    }
    auto fetch = legacy ? "fetch_and_" : "fetch_";
    auto after = legacy ? "_and_fetch" : "_fetch";
    size_t n = legacy ? 10 : 6;
    if (key.size() <= n) return 0;
    if (key.substr(0,n) == fetch) key.remove_prefix(n);
    else if (key.substr(key.size()-n) == after) {
        key.remove_suffix(n);
        flags |= ARM_AFTER;
    } else return 0;
    if (key == "add") return flags | ARM_ADD;
    if (key == "sub") return flags | ARM_SUB;
    if (key == "and") return flags | ARM_AND;
    if (key == "or") return flags | ARM_OR;
    if (key == "xor") return flags | ARM_XOR;
    if (key == "nand") return flags | ARM_NAND;
    return 0;
}

static std::string_view callee(const TokenStreamSoA& ts, uint32_t token) {
    auto name = spelling(ts, token);
    if (arm_memory_builtin(ts.d_kind[token]) || name == "__builtin_bzero") name.remove_prefix(10);
    else if (name.substr(0, 12) == "__builtin___" && name.substr(name.size()-4) == "_chk")
        name.remove_prefix(10);
    return name;
}

ArmSignature& ArmUnit::resolve(const TokenStreamSoA& ts, uint32_t token) {
    auto name = callee(ts, token);
    auto found = symbols.find(name);
    if (found != symbols.end()) {
        if (found->second.declared < token) return found->second;
        auto scoped = block_prototypes.find(name);
        if (scoped != block_prototypes.end())
            for (auto range : scoped->second)
                if (range.first < token && token < range.end) return found->second;
    }
    throw runtime_error("undeclared ARM64 callee " + std::string(name));
}

// SDK inline helpers may reference one another, or form overload sets.
// Only prune recognized inline signatures. Attributes that force emission,
// link aliases or register initializers must keep the entire group alive.
static std::unordered_set<uint32_t> unused_inlines(const TokenStreamSoA& ts, uint32_t first, uint32_t end, bool linux_abi) {
    std::unordered_map<std::string_view,std::vector<ArmJob>> bodies;
    std::vector<ArmJob> skip;
    const auto* kind = ts.d_kind;
    for (uint32_t k = first; k < end;) {
        auto ptr = static_cast<const uint8_t*>(memchr(kind+k,TK_INLINE,end-k));
        if (!ptr) break;
        uint32_t start = uint32_t(ptr-kind);
        k = start+1;
        bool local = start > first && kind[start-1] == TK_STATIC;
        if (local) --start;
        if (start > first && kind[start-1] != TK_SEMI && kind[start-1] != TK_RBRACE) continue;
        bool candidate = linux_abi && local, keep = false;
        auto attributes = [&](uint32_t& at) {
            while (at < end && kind[at] == TK_ATTRIBUTE) {
                if (at+3 >= end || kind[at+1] != TK_LPAREN) return false;
                uint32_t close = ts.d_match[at+1];
                if (close <= at+3 || close >= end) return false;
                for (uint32_t i = at+3; i < close; ++i) {
                    if (kind[i] != TK_IDENT) continue;
                    auto key = spelling(ts,i);
                    if (key.size() > 4 && key.substr(0,2) == "__" && key.substr(key.size()-2) == "__")
                        key = key.substr(2,key.size()-4);
                    if (key == "always_inline" || (local && key == "overloadable")) candidate = true;
                    if (key == "constructor" || key == "destructor" || key == "used" || key == "retain" ||
                        key == "alias" || key == "section" || key == "weak") keep = true;
                }
                at = close+1;
            }
            return true;
        };
        uint32_t id = k;
        while (id+1 < end && attributes(id) && id+1 < end && kind[id+1] != TK_LPAREN &&
               (arm_type_start(kind[id]) || kind[id] == TK_STAR || kind[id] == TK_IDENT)) ++id;
        if (id+1 >= end || kind[id] != TK_IDENT || kind[id+1] != TK_LPAREN) continue;
        auto close = ts.d_match[id+1];
        if (close <= id+1 || close+1 >= end) continue;
        uint32_t body = close+1;
        if (!attributes(body) || body >= end || !candidate || keep) continue;
        if (kind[body] == TK_LBRACE) {
            if (ts.d_match[body] <= body || ts.d_match[body] >= end) continue;
            k = ts.d_match[body]+1;
        } else if (kind[body] == TK_SEMI) k = body+1;
        else continue;
        bodies[spelling(ts,id)].push_back({body,k});
        skip.push_back({start,k});
    }
    std::vector<ArmJob> live;
    auto mark = [&](uint32_t begin, uint32_t past) {
        for (uint32_t i = begin; i < past && !bodies.empty(); ++i) {
            if (kind[i] != TK_IDENT) continue;
            if (linux_abi && i >= 2 && kind[i-2] == TK_TYPEOF && kind[i-1] == TK_LPAREN &&
                i+1 < past && kind[i+1] == TK_RPAREN) continue;
            auto found = bodies.find(spelling(ts,i));
            if (found == bodies.end()) continue;
            live.insert(live.end(),found->second.begin(),found->second.end());
            bodies.erase(found);
        }
    };
    for (auto range : skip) {
        mark(first,range.first);
        first = range.end;
    }
    mark(first,end);
    for (size_t i = 0; i < live.size(); ++i) mark(live[i].first,live[i].end);
    std::unordered_set<uint32_t> unused;
    for (auto& entry : bodies) for (auto range : entry.second) unused.insert(range.first);
    return unused;
}

void ArmUnit::collect(const TokenStreamSoA& ts, const TuDesc& td, const uint32_t* shapes, bool check) {
    uint32_t prev = td.pp_off;
    std::vector<bool> visibility;
    uint32_t pack = 0;
    std::vector<uint32_t> packs;
    auto gap = [&](uint32_t next, bool boundary = false) {
        if (arm_space(ts.d_src, prev, next)) return;
        // Darwin headers carry diagnostics through clang -E -P. The lexer
        // consumes those lines, so validate their spelling in the gap.
        std::string_view rest(ts.d_src+prev,next-prev);
        while (!rest.empty()) {
            auto end = rest.find('\n');
            auto line = rest.substr(0,end);
            auto first = line.find_first_not_of(" \t\r\f\v");
            if (first != line.npos) line = line.substr(first,line.find_last_not_of(" \t\r\f\v")-first+1);
            if (boundary && line == "#pragma options align=power") {
                // On Apple Silicon power alignment uses the natural ABI.
                packs.push_back(pack);
                pack = 0;
            } else if (boundary && line == "#pragma options align=reset") {
                if (packs.empty()) throw runtime_error("unmatched pragma options align=reset");
                pack = packs.back();
                packs.pop_back();
            } else if (boundary && line == "#pragma GCC visibility push(hidden)") visibility.push_back(true);
            else if (boundary && line == "#pragma GCC visibility push(default)") visibility.push_back(false);
            else if (boundary && line == "#pragma GCC visibility pop") {
                if (visibility.empty()) throw runtime_error("unmatched ARM64 visibility pop");
                visibility.pop_back();
            } else if (first != line.npos && line.substr(0,25) != "#pragma clang diagnostic " &&
                       line.substr(0,23) != "#pragma GCC diagnostic " &&
                       line.substr(0,29) != "#pragma clang assume_nonnull " &&
                       line != "#pragma clang attribute push" && line != "#pragma clang attribute pop" &&
                       line.find("#pragma clang attribute (__attribute__((availability(") != 0)
                throw runtime_error("arm64-darwin requires directive-free C (use -E -P) at byte " +
                                std::to_string(prev-td.pp_off));
            if (end == rest.npos) break;
            rest.remove_prefix(end+1);
        }
    };
    bool need_types = false;
    std::unordered_map<std::string_view,ArmLifetime> hooks;
    uint32_t declared = 0;
    auto declare_pending = [&] {
        while (declared < definitions.size()) {
            auto& d = definitions[declared];
            declare(ts, d.range.first, d.range.end, declared, d.local, false,
                    d.attributes && attributes.at(d.attributes-1).terminal);
            ++declared;
        }
    };
    uint32_t start = td.tok_start, end = start + td.tok_count - 1;
    if (std::string_view(ts.d_src+td.pp_off,td.pp_len).find("_Float16") != std::string_view::npos)
        aliases.emplace("_Float16",ArmAlias{ARM_HALF,0});
    if (std::string_view(ts.d_src+td.pp_off,td.pp_len).find("_Atomic") != std::string_view::npos)
        aliases.emplace("_Atomic",ArmAlias{ARM_ATOMIC_SPEC,0});
    auto wide = static_cast<const uint8_t*>(memchr(ts.d_kind+start,TK_INT128,end-start));
    if (!wide) {
        const auto* at = ts.d_kind+start;
        while (at < ts.d_kind+end) {
            auto token = static_cast<const uint8_t*>(memchr(at,TK_ATTRIBUTE,ts.d_kind+end-at));
            if (!token) break;
            if (mode_ti(ts,uint32_t(token-ts.d_kind),end)) { wide = token; break; }
            at = token+1;
        }
    }
    // In a unit using _Atomic alone, leave the potential unqualified
    // wide type IDs empty so _Atomic(struct T) cannot alias an integer.
    if (wide) {
        records.resize(ARM_SCALAR_LAYOUTS);
        for (uint32_t t : {ARM_I128, ARM_U128}) {
            auto& layout = records[t-ARM_RECORD];
            layout.size = layout.align = 16;
            layout.numeric = ARM_INTEGER_PAIR;
            layout.count = 1;
            layout.first_field = fields.size();
            fields.push_back({uint32_t(wide-ts.d_kind),ARM_ULONG,0,0});
            records[arm_qualify_atomic(t)-ARM_RECORD] = layout;
        }
    } else if (aliases.count("_Atomic")) records.resize(2);
    auto cx = static_cast<const uint8_t*>(memchr(ts.d_kind+start,TK_COMPLEX,end-start));
    if (cx) {
        if (!wide) records.resize(4);
        for (uint32_t t : {ARM_CF32,ARM_CF64}) {
            auto& layout = records[t-ARM_RECORD];
            layout.hfa = t == ARM_CF32 ? ARM_FLOAT : ARM_DOUBLE;
            layout.align = arm_size(layout.hfa);
            layout.size = 2*layout.align;
            layout.count = 2;
            layout.numeric = ARM_COMPLEX_PAIR;
            layout.first_field = fields.size();
            for (uint32_t i = 0; i < 2; ++i)
                fields.push_back({uint32_t(cx-ts.d_kind),layout.hfa,i*layout.align,0});
        }
    }
    // Avoid consuming layout slots on SDK prototypes that are never
    // referenced. Build this index lazily for units with record types.
    std::unordered_map<std::string_view,uint32_t> last_use;
    auto referenced = [&](uint32_t first, uint32_t past) {
        if (sources.empty()) return true;
        if (last_use.empty()) {
            for (uint32_t k = first; k < end; ++k)
                if (ts.d_kind[k] == TK_IDENT) last_use[callee(ts,k)] = k;
        }
        for (uint32_t k = first; k+1 < past; ++k)
            if (ts.d_kind[k] == TK_IDENT && (ts.d_kind[k+1] == TK_LPAREN ||
                (k > first && ts.d_kind[k-1] == TK_LPAREN && ts.d_kind[k+1] == TK_RPAREN)) &&
                (last_use[spelling(ts,k)] >= past || symbols.count(spelling(ts,k)))) return true;
        return false;
    };
    bool checked_inlines = false;
    std::unordered_set<uint32_t> unused;
    auto unused_inline = [&](uint32_t pos) {
        if (!checked_inlines) {
            unused = unused_inlines(ts,td.tok_start,end,linux_abi);
            checked_inlines = true;
        }
        return unused.count(pos) != 0;
    };
    // Type names in constant declarations may refer to a lazily materialized
    // record. Resolve those layouts before evaluating the expression.
    auto requirement = [&](uint32_t at, uint32_t limit, uint32_t& alignment) {
        if (at+2 >= limit || ts.d_kind[at+1] != TK_LPAREN ||
            ts.d_match[at+1] <= at+2 || ts.d_match[at+1] >= limit)
            throw runtime_error("invalid ARM64 declaration argument");
        ArmParser q{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
        q.host_aliases = &aliases;
        q.host_tags = &tags;
        q.file_objects = &ts;
        q.plain_char = plain_char;
        q.pos = at+2;
        q.end = ts.d_match[at+1];
        for (uint32_t h = q.pos; h < q.end; ++h)
            if (ts.d_kind[h] == TK_IDENT && ts.d_kind[h-1] != TK_DOT)
                record_type(ts,h);
        Constant value = 0;
        bool test = ts.d_kind[at] == TK_STATIC_ASSERT;
        if (!test && q.type_at(q.pos)) {
            uint32_t t = arm_pointer(q,arm_specifier(q));
            if (t == ARM_INVALID || t == ARM_VOID) throw runtime_error("invalid ARM64 alignment type");
            value = q.specified_align(at+2,t);
            if (!value) value = arm_record(t) ? records.at(t-ARM_RECORD).align : arm_size(t);
        } else if (!integer_expr(q,value)) throw runtime_error("expected ARM64 constant expression");
        if (test) {
            if (q.take(TK_COMMA)) {
                if (!q.take(TK_STR)) throw runtime_error("expected static assertion message");
                while (q.take(TK_STR)) {}
            }
            if (!value) throw runtime_error("static assertion failed at byte " + std::to_string(ts.d_off[at]-td.pp_off));
        } else {
            if (value > (1u<<20) || (value & (value-1))) throw runtime_error("invalid ARM64 alignment");
            alignment = std::max(alignment,uint32_t(value));
        }
        if (q.pos != q.end) throw runtime_error("invalid ARM64 constant declaration");
        return q.end+1;
    };
    while (start < end) {
        gap(ts.d_off[start],true);
        prev = ts.d_off[start];
        if (ts.d_kind[start] == TK_HASH && start+4 < end && spelling(ts,start+1) == "pragma" &&
            spelling(ts,start+2) == "pack" && ts.d_kind[start+3] == TK_LPAREN) {
            gap(ts.d_off[start]);
            uint32_t i = start+4, close = ts.d_match[start+3];
            if (close < i || close >= end) throw runtime_error("invalid pragma pack");
            if (i == close) pack = 0;
            if (i < close && spelling(ts,i) == "push") {
                packs.push_back(pack);
                if (++i < close && ts.d_kind[i++] != TK_COMMA) throw runtime_error("invalid pack push");
            } else if (i < close && spelling(ts,i) == "pop") {
                if (packs.empty()) throw runtime_error("unmatched pack pop");
                pack = packs.back();
                packs.pop_back();
                ++i;
            }
            if (i < close) {
                auto a = arm_number(ts.d_src+ts.d_off[i], ts.d_len[i]);
                if (i+1 != close || a.type == ARM_INVALID || a.value > 16 || (a.value & (a.value-1)))
                    throw runtime_error("invalid ARM64 packing alignment");
                pack = a.value;
            }
            start = close+1;
            prev = ts.d_off[close]+ts.d_len[close];
            continue;
        }
        if (ts.d_kind[start] == TK_STATIC_ASSERT) {
            uint32_t unused = 0;
            auto past = requirement(start,end,unused);
            if (past >= end || ts.d_kind[past] != TK_SEMI) throw runtime_error("expected semicolon after assertion");
            for (; start <= past; ++start) {
                gap(ts.d_off[start]);
                prev = ts.d_off[start]+ts.d_len[start];
            }
            continue;
        }
        if (ts.d_kind[start] == TK_ASM) {
            uint32_t last = file_assembly(ts,start,end);
            for (; start <= last; ++start) {
                gap(ts.d_off[start]);
                prev = ts.d_off[start]+ts.d_len[start];
            }
            continue;
        }
        if (ts.d_kind[start] == TK_SEMI) {
            gap(ts.d_off[start]);
            prev = ts.d_off[start]+ts.d_len[start];
            ++start;
            continue;
        }
        uint32_t first = start;
        bool local = false, ext = false, inlined = false, attributed = false;
        ArmAttributes attrs;
        attrs.hidden = !visibility.empty() && visibility.back();
        while (start < end) {
            uint8_t op = ts.d_kind[start];
            if (op == TK_ATTRIBUTE && start+1 < end && ts.d_kind[start+1] == TK_LPAREN) {
                gap(ts.d_off[start]);
                attributed = true;
                uint32_t close = attrs.parse(ts,start,end,*this)-1;
                start = close+1;
                prev = ts.d_off[close] + ts.d_len[close];
                continue;
            }
            if (op == TK_ALIGNAS) {
                gap(ts.d_off[start]);
                start = requirement(start,end,attrs.align);
                prev = ts.d_off[start-1]+ts.d_len[start-1];
                attributed = true;
                continue;
            }
            if (arm_qualifier(op) && start+1 < end &&
                (ts.d_kind[start+1] == TK_STATIC || ts.d_kind[start+1] == TK_EXTERN ||
                 ts.d_kind[start+1] == TK_ATTRIBUTE)) attrs.read_only |= op == TK_CONST;
            else if (op == TK_STATIC && !ext && !local) local = true;
            else if (op == TK_EXTERN && !local && !ext) ext = true;
            else if (op == TK_THREAD && !attrs.tls) attrs.tls = true;
            else if (op == TK_INLINE && !inlined) inlined = true;
            else if (op == TK_NORETURN) attrs.terminal = true;
            else if (op == TK_EXTENSION) {}
            else break;
            gap(ts.d_off[start]);
            prev = ts.d_off[start] + ts.d_len[start];
            ++start;
        }
        if (start == end) throw runtime_error("missing ARM64 declaration");
        uint32_t shape = shapes ? shapes[first/2] : 0;
        if (!shapes || check) {
            uint32_t ref = arm_declaration(ts.d_src, ts.d_kind, ts.d_off, ts.d_len, ts.d_match, first, start, end);
            if (shapes && shape != ref)
                throw runtime_error("ARM64 declaration mismatch at byte " + std::to_string(ts.d_off[first]));
            shape = ref;
        }
        uint32_t j = first+(shape & ARM_DECL_LENGTH);
        if (!shape || j < start || j >= end || (ts.d_kind[j] != TK_SEMI && ts.d_kind[j] != TK_LBRACE))
            throw runtime_error("incomplete ARM64 declaration at byte " + std::to_string(ts.d_off[first]));
        ++declarations;
        declaration_tokens += j-first+uint32_t(ts.d_kind[j] == TK_SEMI);
        bool alias = shape & ARM_DECL_ALIAS, tagged = shape & ARM_DECL_TAG;
        bool initializer = shape & ARM_DECL_INIT, function = shape & ARM_DECL_FN;
        bool pointer_object = shape & ARM_DECL_PTR;
        if (linux_abi && ext && ts.d_kind[start] == TK_TYPEOF) declare_pending();
        // EXPORT_SYMBOL repeats an existing declaration as extern
        // typeof(name) name. Only the identical redeclaration is redundant.
        if (linux_abi && ext && !attributed && j == start+5 && ts.d_kind[j] == TK_SEMI &&
            ts.d_kind[start] == TK_TYPEOF && ts.d_kind[start+1] == TK_LPAREN &&
            ts.d_kind[start+2] == TK_IDENT && ts.d_kind[start+3] == TK_RPAREN &&
            ts.d_kind[start+4] == TK_IDENT && spelling(ts,start+2) == spelling(ts,start+4) &&
            (symbols.count(spelling(ts,start+2)) || global_names.count(spelling(ts,start+2)))) {
            prev = ts.d_off[j]+ts.d_len[j];
            start = j+1;
            continue;
        }
        uint32_t spec = start;
        while (spec < j && arm_qualifier(ts.d_kind[spec])) ++spec;
        if (attrs.lifetime.active() && ts.d_kind[j] == TK_SEMI && (alias || !function || initializer || pointer_object))
            throw runtime_error("initializer attribute requires an ARM64 function");
        if (attrs.tls && (alias || (function && !initializer)))
            throw runtime_error("invalid thread-local declaration");
        if (ts.d_kind[j] == TK_SEMI) {
            uint32_t head = alias ? start+1 : spec;
            ArmAttributes tag_attrs;
            if (alias) {
                while (head < j && arm_qualifier(ts.d_kind[head])) ++head;
                if (head+1 < j && ts.d_kind[head] == TK_ATTRIBUTE && ts.d_kind[head+1] == TK_LPAREN) {
                    auto next = ts.d_match[head+1]+1;
                    if (next < j && (ts.d_kind[next] == TK_STRUCT || ts.d_kind[next] == TK_UNION)) {
                        head = tag_attrs.parse(ts,head,j,*this);
                        if (tag_attrs.unsupported || tag_attrs.descriptor || !tag_attrs.section.empty() ||
                            !tag_attrs.alias.empty() || tag_attrs.align > 16) head = start+1;
                    }
                }
            }
            bool record = head < j && (ts.d_kind[head] == TK_STRUCT || ts.d_kind[head] == TK_UNION);
            uint32_t open = head+1;
            uint32_t record_pack = pack;
            while (record && open < j && ts.d_kind[open] == TK_ATTRIBUTE) {
                if (open+5 < j && ts.d_match[open+1] == open+5 && ts.d_match[open+2] == open+4 &&
                    (spelling(ts,open+3) == "packed" || spelling(ts,open+3) == "__packed__")) {
                    record_pack = 1;
                    open += 6;
                    continue;
                }
                open = tag_attrs.parse(ts,open,j,*this);
                if (tag_attrs.unsupported || tag_attrs.descriptor || tag_attrs.align)
                    throw runtime_error("unsupported ARM64 tag attribute at byte " + std::to_string(ts.d_off[head]));
            }
            bool named = record && open < j && ts.d_kind[open] == TK_IDENT;
            if (named) ++open;
            bool body = record && open < j && ts.d_kind[open] == TK_LBRACE;
            uint32_t after = body ? ts.d_match[open]+1 : j;
            // GNU trailing tag attributes apply to the layout itself.
            while (after+5 < j && ts.d_kind[after] == TK_ATTRIBUTE &&
                   ts.d_kind[after+1] == TK_LPAREN && ts.d_match[after+1] == after+5 &&
                   ts.d_kind[after+2] == TK_LPAREN && ts.d_match[after+2] == after+4) {
                auto attr = spelling(ts,after+3);
                if (attr == "packed" || attr == "__packed__") record_pack = 1;
                else if (attr != "may_alias" && attr != "__may_alias__") break;
                after += 6;
            }
            // Availability and Swift annotations can follow a tag-only
            // definition. Retain its layout for a later C typedef.
            if (body && !alias && after < j && ts.d_kind[after] == TK_ATTRIBUTE) {
                ArmAttributes meta;
                while (after < j && ts.d_kind[after] == TK_ATTRIBUTE) {
                    auto past = meta.parse(ts,after,j,*this);
                    if (meta.unsupported || meta.align || meta.descriptor || !meta.section.empty() ||
                        !meta.alias.empty() || meta.lifetime.active()) break;
                    after = past;
                }
            }
            bool simple_alias = false;
            if (alias && body && after < j && ts.d_kind[after] == TK_IDENT) {
                auto past = after+1;
                ArmAttributes meta;
                while (past < j && ts.d_kind[past] == TK_ATTRIBUTE) past = meta.parse(ts,past,j,*this);
                simple_alias = past == j && !meta.unsupported && !meta.descriptor && !meta.lifetime.active() &&
                               meta.section.empty() && meta.alias.empty();
                if (simple_alias && meta.align) tag_attrs.align = meta.align;
            }
            bool transparent = alias && body && ts.d_kind[head] == TK_UNION && after+7 == j &&
                ts.d_kind[after] == TK_IDENT && ts.d_kind[after+1] == TK_ATTRIBUTE &&
                ts.d_kind[after+2] == TK_LPAREN && ts.d_match[after+2] == after+6 &&
                (spelling(ts,after+4) == "__transparent_union__" || spelling(ts,after+4) == "transparent_union");
            bool declarators = alias && body && after+1 < j &&
                               (ts.d_kind[after] == TK_STAR || ts.d_kind[after] == TK_LPAREN ||
                                (ts.d_kind[after] == TK_IDENT && (ts.d_kind[after+1] == TK_LBRACK ||
                                 ts.d_kind[after+1] == TK_COMMA || ts.d_kind[after+1] == TK_LPAREN)));
            // File-scope member lists can introduce enumerators even when
            // the same declaration also defines an object.
            if (body) {
                for (uint32_t e = open+1; e < ts.d_match[open]; ++e)
                    if (ts.d_kind[e] == TK_ENUM && ts.d_kind[e+1] == TK_LBRACE)
                        enumeration(ts,e,ts.d_match[e+1]+1,false);
            }
            if (transparent) {
                // Darwin's dispatch_object_t passes any member pointer in
                // one integer register. Preserve the union for explicit
                // objects and check member types at direct and indirect calls.
                auto& tag = sources.emplace(head,Tag{head,open,ts.d_match[open]+1,record_pack,after}).first->second;
                if (named && !layouts.emplace(spelling(ts,open-1),head).second)
                    throw runtime_error("duplicate ARM64 record tag");
                for (uint32_t k = open+1; k+2 < ts.d_match[open]; ++k)
                    if ((ts.d_kind[k] == TK_STRUCT || ts.d_kind[k] == TK_UNION) &&
                        ts.d_kind[k+1] == TK_IDENT && ts.d_kind[k+2] == TK_STAR &&
                        !layouts.count(spelling(ts,k+1))) reserve_tag(ts,k+1);
                auto t = build_layout(ts,tag);
                if (!arm_record(t)) throw runtime_error("unsupported ARM64 transparent union");
                auto& rec = records[t-ARM_RECORD];
                if (rec.size != 8 || !rec.count) throw runtime_error("expected ARM64 pointer union");
                for (uint32_t k = 0; k < rec.count; ++k) {
                    auto f = fields[rec.first_field+k];
                    if (f.bits || f.type < ARM_PTR || arm_record(f.type) || arm_callback(f.type))
                        throw runtime_error("expected ARM64 pointer union member");
                }
                rec.numeric = ARM_POINTER_UNION;
            } else if (head < j && ts.d_kind[head] == TK_ENUM && !function && !initializer && (alias || tag_only(ts,head,j))) {
                enumeration(ts, head, j, alias);
            } else if (body && (declarators || simple_alias ||
                         (!alias && after == j))) {
                std::vector<uint32_t> completions;
                for (uint32_t e = open+1; e < ts.d_match[open]; ++e) {
                    // File-scope tags declared inside a member list can
                    // also be used without ever referring to the outer tag.
                    if ((ts.d_kind[e] == TK_STRUCT || ts.d_kind[e] == TK_UNION) &&
                        e+2 < ts.d_match[open] && ts.d_kind[e+1] == TK_IDENT && ts.d_kind[e+2] == TK_LBRACE) {
                        sources.emplace(e, Tag{e,e+2,ts.d_match[e+2]+1,record_pack,UINT32_MAX});
                        if (!layouts.emplace(spelling(ts,e+1),e).second)
                            throw runtime_error("duplicate nested ARM64 record tag");
                        if (opaque.count(spelling(ts,e+1))) completions.push_back(e);
                    }
                }
                sources.emplace(head, Tag{head, open, ts.d_match[open]+1, record_pack, simple_alias ? after : UINT32_MAX});
                if (named && !layouts.emplace(spelling(ts,open-1), head).second)
                    throw runtime_error("duplicate ARM64 record tag");
                // Register every nested tag before completing any layout.
                // A forward-declared union may itself contain forward tags.
                for (auto entry : completions) build_layout(ts,sources.at(entry));
                if (declarators) {
                    auto t = build_layout(ts,sources.at(head));
                    ArmEmitter<ArmFlowCode> p{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
                    p.plain_char = plain_char;
                    p.host_aliases = &aliases;
                    p.host_tags = &tags;
                    p.pos = after;
                    p.end = j+1;
                    if (t != ARM_INVALID) alias_declarators(ts,p,t,head,tag_attrs,false);
                    if (ts.d_kind[after] == TK_IDENT && ts.d_kind[after+1] == TK_LBRACK &&
                        (!aliases.count(spelling(ts,after)) || p.pos != j))
                        throw runtime_error("invalid ARM64 record array typedef");
                } else if (alias && !alias_records.emplace(spelling(ts,after), head).second)
                    throw runtime_error("duplicate ARM64 record typedef");
                if (named && opaque.count(spelling(ts,open-1)))
                    build_layout(ts,sources.at(head));
                if (alias && !declarators && tag_attrs.align && build_layout(ts,sources.at(head)) != ARM_INVALID)
                    aliases.at(spelling(ts,after)).alignment = tag_attrs.align;
            } else if (body && !alias && !function && !tag_only(ts,head,j)) {
                // A file-scope definition with a declarator completes the
                // same tag as a standalone definition, including earlier
                // pointer typedefs and references inside the body.
                if (named && !layouts.emplace(spelling(ts,open-1), head).second)
                    throw runtime_error("duplicate ARM64 record tag");
                auto& object = sources.emplace(head, Tag{head,open,ts.d_match[open]+1,
                                                       record_pack,UINT32_MAX}).first->second;
                auto type = build_layout(ts,object);
                if (type == ARM_INVALID) throw runtime_error("unsupported ARM64 inline object layout");
                if (initializer) declare_pending();
                variable(ts, start, j+1, local, ext, false, type, after, attrs);
            } else if (alias) {
                type_alias(ts, start+1, j+1);
                if (!callbacks.empty()) declare_pending();
            } else if (function && !initializer && !pointer_object) {
                uint32_t name = UINT32_MAX;
                for (uint32_t k = start; k < j; ++k) {
                    if (ts.d_kind[k] == TK_ATTRIBUTE) {
                        k = attrs.parse(ts,k,j,*this)-1;
                    } else if (ts.d_kind[k] == TK_LPAREN) {
                        if (k > start && ts.d_kind[k-1] == TK_IDENT) name = k-1;
                        k = ts.d_match[k];
                    }
                }
                if (attrs.lifetime.active()) {
                    if (name == UINT32_MAX || !attrs.alias.empty()) throw runtime_error("invalid ARM64 initializer declaration");
                    hooks[spelling(ts,name)].merge(attrs.lifetime);
                    need_types = true;
                }
                if (!attrs.alias.empty()) {
                    if (name == UINT32_MAX || attrs.unsupported || local || !attrs.section.empty())
                        throw runtime_error("unsupported ARM64 function alias");
                    alias_symbols.push_back({spelling(ts,name),attrs.alias,attrs.descriptor,attrs.hidden});
                }
                // Clang overloadable functions use mangled symbols. Never
                // install them as ordinary C imports on a name collision.
                if (!attrs.overloadable && (!attrs.alias.empty() ||
                    (referenced(start,j+1) && !(inlined && !ext && unused_inline(j)))))
                    declare(ts, start, j+1, UINT32_MAX, local || (inlined && !ext), attrs.hidden, attrs.terminal);
            } else if (tagged && !initializer && tag_only(ts, start, j)) {
                // A pointer in an intervening prototype must retain the
                // same identity when a later declaration completes the tag.
                if (record && head+2 == j && ts.d_kind[head+1] == TK_IDENT) {
                    if (!layouts.count(spelling(ts,head+1))) reserve_tag(ts,head+1);
                }
            } else if (ext && !initializer &&
                       (tagged || (spec < j && ts.d_kind[spec] == TK_IDENT && !aliases.count(spelling(ts,spec)) &&
                                    !alias_records.count(spelling(ts,spec))))) {
                // A complete tagged object has a usable address and size
                // even when the declaration does not use a typedef.
                if (ts.d_kind[head] == TK_ENUM && head+2 < j && ts.d_kind[head+1] == TK_IDENT)
                    variable(ts,start,j+1,local,true,false,ARM_INVALID,0,attrs);
                else if (record && head+2 < j && ts.d_kind[head+1] == TK_IDENT) {
                    auto type = record_type(ts,head+1);
                    if (arm_record(type) && records.at(type-ARM_RECORD).size)
                        variable(ts,start,j+1,local,true,false,ARM_INVALID,0,attrs);
                }
            } else if (!inlined && !attrs.unsupported) {
                if (initializer) declare_pending();
                variable(ts, start, j+1, local, ext, false, ARM_INVALID, 0, attrs);
            } else throw runtime_error("unsupported ARM64 object at byte " + std::to_string(ts.d_off[start]-td.pp_off));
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
            if (inlined && !ext && !attrs.lifetime.active() && !(attrs.descriptor & 0x20)) {
                if (unused_inline(body)) {
                    start = j+1;
                    continue;
                }
            }
            if (attrs.unsupported || !attrs.alias.empty()) throw runtime_error("unsupported attribute on ARM64 definition at byte " + std::to_string(ts.d_off[start]));
            // A plain C99 inline body supplies a copy for its own unit.
            // Exporting each SDK inline would create duplicate definitions.
            if (inlined && !ext) local = true;
            if (j+1-start > ARM_BODY_TOKENS)
                throw runtime_error("ARM64 function exceeds " + std::to_string(ARM_BODY_TOKENS) + " tokens");
            // Route before submission. Both kernels share one command
            // buffer, with no CPU readback between parsing passes.
            // Statement jobs reserve three words per token plus the frame.
            bool flow = ts.d_kind[body+1] != TK_RETURN || j+1-start > 48;
            uint32_t calls = 0;
            uint32_t ref_start = refs.size();
            uint32_t commas = 0;
            bool registered = false;
            struct LocalTag { std::string_view name; uint32_t type, end, alignment = 0; };
            std::vector<LocalTag> local_tags, local_aliases;
            auto type_ref = [&](uint32_t token) {
                if (ts.d_kind[token] != TK_IDENT) return false;
                if (token > start && (ts.d_kind[token-1] == TK_STRUCT || ts.d_kind[token-1] == TK_UNION)) {
                    uint32_t type = ARM_INVALID;
                    for (auto it = local_tags.rbegin(); it != local_tags.rend(); ++it)
                        if (token < it->end && it->name == spelling(ts,token)) { type = it->type; break; }
                    if (type == ARM_INVALID) type = record_type(ts, token);
                    if (type == ARM_INVALID && token+1 < j && ts.d_kind[token+1] == TK_STAR)
                        type = ARM_VOID;
                    if (type == ARM_INVALID) throw runtime_error("unsupported ARM64 record " + std::string(spelling(ts,token)));
                    refs.push_back({token, ARM_ALIAS, type, 0});
                    return true;
                }
                for (auto it = local_aliases.rbegin(); it != local_aliases.rend(); ++it) {
                    if (token >= it->end || it->name != spelling(ts,token)) continue;
                    refs.push_back({token,ARM_ALIAS,it->type,it->alignment});
                    return true;
                }
                if (!alias_records.empty() && alias_records.count(spelling(ts,token))) record_type(ts, token);
                if (aliases.empty()) return false;
                auto a = aliases.find(spelling(ts, token));
                if (a == aliases.end()) return false;
                refs.push_back({token, ARM_ALIAS, a->second.type, a->second.alignment});
                return true;
            };
            bool nested_signature = false;
            uint32_t function_id = UINT32_MAX;
            for (uint32_t k = start; k < body; ++k) {
                if (function_id == UINT32_MAX && ts.d_kind[k] == TK_ATTRIBUTE && k+3 < body) {
                    auto key = spelling(ts,k+3);
                    if (key == "constructor" || key == "__constructor__" ||
                        key == "destructor" || key == "__destructor__") {
                        k = attrs.parse(ts,k,body,*this)-1;
                        attributed = true;
                        continue;
                    }
                }
                if (function_id == UINT32_MAX && ts.d_kind[k] == TK_IDENT && ts.d_kind[k+1] == TK_LPAREN)
                    function_id = k;
                if ((!aliases.empty() || !sources.empty()) && type_ref(k)) flow = true;
                if ((ts.d_kind[k] == TK_LPAREN && ts.d_kind[k+1] == TK_STAR) ||
                    (ts.d_kind[k] == TK_RBRACK && ts.d_kind[k+1] == TK_LBRACK)) nested_signature = true;
                auto op = ts.d_kind[k];
                if (op == TK_SEMI || op == TK_ELLIPSIS || (op == TK_COMMA && ++commas >= 8) ||
                    op == TK_LBRACK || op == TK_STAR || arm_qualifier(op) ||
                    (arm_type_start(op) && op != TK_INT_KW && op != TK_SIGNED &&
                     op != TK_UNSIGNED && (op != TK_VOID || k == start))) flow = true;
            }
            if (attrs.lifetime.active()) {
                if (function_id == UINT32_MAX) throw runtime_error("invalid ARM64 initializer definition");
                hooks[spelling(ts,function_id)].merge(attrs.lifetime);
                need_types = true;
            }
            if (nested_signature) {
                declare_pending();
                declare(ts,start,j+1,uint32_t(definitions.size()),local,false,attrs.terminal);
                registered = flow = true;
                std::sort(refs.begin()+ref_start,refs.end(),
                          [](ArmBinding a,ArmBinding b){ return a.token < b.token; });
            }
            struct Static { std::string_view name; ArmBinding ref; uint32_t end; };
            std::vector<Static> statics;
            struct SavedEnum { std::string_view name; uint32_t end; uint64_t value; bool existed; };
            std::vector<SavedEnum> saved;
            auto restore_enums = [&](uint32_t pos) {
                while (!saved.empty() && saved.back().end <= pos) {
                    auto old = saved.back();
                    saved.pop_back();
                    if (old.existed) enumerators[old.name] = old.value;
                    else enumerators.erase(old.name);
                }
            };
            auto block_enum = [&](uint32_t open, uint32_t close, uint32_t scope) {
                ArmParser e{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
                e.plain_char = plain_char;
                e.host_aliases = &aliases;
                e.host_tags = &tags;
                e.pos = open+1;
                e.end = close;
                uint64_t value = 0;
                do {
                    if (e.peek() != TK_IDENT) throw runtime_error("invalid ARM64 enumerator");
                    auto name = spelling(ts,e.pos++);
                    if ((e.take(TK_ASSIGN) && !integer_expr(e,value)) ||
                        (value > 0xffffffffu && value < 0xffffffff80000000ull))
                        throw runtime_error("invalid ARM64 enumerator value");
                    auto old = enumerators.find(name);
                    saved.push_back({name,ts.d_match[scope],old == enumerators.end() ? 0u : old->second,
                                     old != enumerators.end()});
                    enumerators[name] = value++;
                } while (e.take(TK_COMMA) && e.pos < close);
                if (e.pos != close) throw runtime_error("unsupported ARM64 enumerator");
            };
            // A tag is visible inside its own definition. Temporarily shadow
            // both the file-scope layout and any incomplete forward tag.
            auto block_record = [&](Tag& layout, uint32_t past) {
                if (layout.open == layout.first+1) return build_layout(ts,layout);
                auto key = spelling(ts,layout.open-1);
                auto tag = tags.extract(key);
                auto prior = opaque.extract(key);
                auto outer = layouts.extract(key);
                reserve_tag(ts,layout.open-1);
                auto type = build_layout(ts,layout,0,opaque.at(key));
                tags.erase(key);
                opaque.erase(key);
                if (tag) tags.insert(std::move(tag));
                if (prior) opaque.insert(std::move(prior));
                if (outer) layouts.insert(std::move(outer));
                local_tags.push_back({key,type,past});
                return type;
            };
            // Recover the shared specifier of a local declarator, including
            // "int a[2][3] = {{1}}, *b, (*c)[3]". Skip balanced prior
            // dimensions and initializers, then apply only this item's stars.
            auto local_type = [&](uint32_t id) -> uint32_t {
                ArmParser decl{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
                decl.plain_char = plain_char;
                if (refs.size() != ref_start) decl.bindings = refs.data()+ref_start;
                decl.binding_count = refs.size()-ref_start;
                decl.end = decl.pos = id;
                while (decl.pos > body+1 && (ts.d_kind[decl.pos-1] == TK_STAR ||
                       arm_qualifier(ts.d_kind[decl.pos-1]))) --decl.pos;
                uint32_t stars = decl.pos;
                if (stars > body+1 && ts.d_kind[stars-1] == TK_COMMA) {
                    --decl.pos;
                    while (decl.pos > body+1) {
                        auto prev = ts.d_kind[decl.pos-1];
                        if (prev == TK_RPAREN || prev == TK_RBRACK || prev == TK_RBRACE) {
                            auto open = ts.d_match[decl.pos-1];
                            if (open <= body || open >= decl.pos-1) return ARM_INVALID;
                            if (prev == TK_RBRACE && ts.d_kind[open-1] != TK_ASSIGN) break;
                            decl.pos = open;
                        } else if (prev == TK_SEMI || prev == TK_LBRACE || prev == TK_COLON ||
                                   prev == TK_LPAREN || prev == TK_LBRACK) break;
                        else --decl.pos;
                    }
                } else {
                    while (decl.pos > body+2 && ts.d_kind[decl.pos-1] == TK_RPAREN) {
                        uint32_t open = ts.d_match[decl.pos-1];
                        if (open <= body+1 || open >= decl.pos-1 || ts.d_kind[open-1] != TK_ATTRIBUTE) break;
                        decl.pos = open-1;
                    }
                    while (decl.pos > body+1 && decl.type_at(decl.pos-1)) --decl.pos;
                }
                if (decl.pos >= stars || !decl.type_at(decl.pos)) return ARM_INVALID;
                uint32_t t = arm_specifier(decl);
                if (t == ARM_INVALID) return ARM_INVALID;
                // A trailing qualifier can be consumed with the specifier.
                if (decl.pos < stars) decl.pos = stars;
                t = arm_pointer(decl,t);
                return decl.pos == id ? t : uint32_t(ARM_INVALID);
            };
            uint32_t func_string = UINT32_MAX, tls_uses = 0;
            std::vector<ArmJob> neon_constants;
            for (uint32_t k = body+1; k < j; ++k) {
                auto op = ts.d_kind[k];
                if (!saved.empty()) restore_enums(k);
                if (!neon_constants.empty() && neon_constants.back().first == k) {
                    // The final operand is an integer constant expression.
                    // Stage compound forms in lexical order, including nested calls.
                    ArmParser q{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
                    q.plain_char = plain_char;
                    q.host_aliases = &aliases;
                    q.host_tags = &tags;
                    q.file_objects = &ts;
                    q.pos = k;
                    q.end = neon_constants.back().end;
                    neon_constants.pop_back();
                    uint64_t value;
                    if (!integer_expr(q,value) || q.pos != q.end || value > 64)
                        throw runtime_error("invalid ARM64 NEON immediate");
                    refs.push_back({k,ARM_EVAL,uint32_t(value),q.end});
                    k = q.end-1;
                    continue;
                }
                if (op == TK_ALIGNOF && k+3 < j && ts.d_kind[k+1] == TK_LPAREN &&
                    ts.d_kind[k+2] == TK_IDENT && ts.d_kind[k+3] == TK_RPAREN) {
                    auto found = global_names.find(spelling(ts,k+2));
                    if (found != global_names.end() && globals[found->second].attrs.align)
                        refs.push_back({k,ARM_EVAL,globals[found->second].attrs.align,0});
                }
                if (op == TK_STATIC_ASSERT || op == TK_ALIGNAS) {
                    uint32_t alignment = 0, past = requirement(k,j,alignment);
                    refs.push_back({k,ARM_EVAL,alignment,past});
                    flow = true;
                    k = past-1;
                    continue;
                }
                if (op == TK_TYPEDEF) {
                    ArmEmitter<ArmFlowCode> decl{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
                    decl.host_aliases = &aliases;
                    decl.host_tags = &tags;
                    decl.plain_char = plain_char;
                    decl.pos = k+1;
                    decl.end = j;
                    ArmAttributes attr;
                    while (decl.peek() == TK_ATTRIBUTE) {
                        decl.pos = attr.parse(ts,decl.pos,decl.end,*this);
                        if (attr.unsupported || attr.descriptor ||
                            !attr.section.empty() || !attr.alias.empty())
                            throw runtime_error("unsupported ARM64 local typedef attributes");
                    }
                    uint32_t scope = k;
                    while (scope > body && (ts.d_kind[scope] != TK_LBRACE || ts.d_match[scope] < k)) --scope;
                    uint32_t open = decl.pos+1;
                    if (open < j && ts.d_kind[open] == TK_IDENT) ++open;
                    uint32_t t = ARM_INVALID;
                    if ((decl.peek() == TK_STRUCT || decl.peek() == TK_UNION) &&
                        open < j && ts.d_kind[open] == TK_LBRACE && ts.d_match[open] > open && ts.d_match[open] < j) {
                        Tag layout{decl.pos,open,ts.d_match[open]+1,pack,UINT32_MAX};
                        t = block_record(layout,ts.d_match[scope]);
                        decl.pos = layout.end;
                    } else if (decl.peek() == TK_ENUM && open < j && ts.d_kind[open] == TK_LBRACE &&
                               ts.d_match[open] > open && ts.d_match[open] < j) {
                        block_enum(open,ts.d_match[open],scope);
                        t = ARM_INT;
                        decl.pos = ts.d_match[open]+1;
                    } else {
                        // A block-scope type can shadow a file-scope name.
                        // Look up the innermost still-visible declaration.
                        auto at = decl.pos;
                        while (at < j && arm_qualifier(ts.d_kind[at])) ++at;
                        bool tag = at < j && (ts.d_kind[at] == TK_STRUCT || ts.d_kind[at] == TK_UNION);
                        if (tag) ++at;
                        if (at < j && ts.d_kind[at] == TK_IDENT) {
                            auto& visible = tag ? local_tags : local_aliases;
                            for (auto it = visible.rbegin(); it != visible.rend(); ++it) {
                                if (at >= it->end || it->name != spelling(ts,at)) continue;
                                t = it->type;
                                if (!attr.align && ts.d_kind[at+1] != TK_STAR) attr.align = it->alignment;
                                decl.pos = at+1;
                                while (arm_qualifier(decl.peek())) ++decl.pos;
                                break;
                            }
                        }
                        if (t == ARM_INVALID) t = arm_specifier(decl);
                    }
                    const uint32_t base = t;
                    auto directive = refs.size();
                    refs.push_back({k,ARM_EVAL,0,0});
                    do {
                        uint32_t name = UINT32_MAX;
                        auto item = attr;
                        t = arm_pointer(decl,base);
                        if (t != ARM_INVALID && decl.peek() == TK_LPAREN) t = callback_object(decl,t,name,0);
                        else if (decl.peek() == TK_IDENT) name = decl.pos++;
                        if (t != ARM_INVALID && decl.take(TK_LBRACK)) {
                            ArmParser bounds{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
                            bounds.plain_char = plain_char;
                            bounds.host_aliases = &aliases;
                            bounds.host_tags = &tags;
                            bounds.pos = decl.pos;
                            bounds.end = j;
                            t = row_type(bounds,t,0,false,true);
                            if (arm_record(t) && records.at(t-ARM_RECORD).numeric == ARM_VARIABLE_ROW) {
                                if (bounds.pos >= j || records.size() >= ARM_RECORD_LIMIT)
                                    throw runtime_error("unsupported ARM64 variable array typedef");
                                // Each typedef evaluates its bound at the declaration,
                                // even for another alias of the same element type.
                                auto shape = records.at(t-ARM_RECORD);
                                shape.numeric = ARM_VARIABLE_TYPEDEF;
                                t = ARM_RECORD+uint32_t(records.size());
                                records.push_back(shape);
                                ++refs[directive].type;
                                refs.push_back({decl.pos,ARM_EVAL,t,bounds.pos});
                            }
                            decl.pos = bounds.pos;
                        }
                        while (decl.peek() == TK_ATTRIBUTE) {
                            decl.pos = item.parse(ts,decl.pos,decl.end,*this);
                            if (item.unsupported || item.descriptor || !item.section.empty() || !item.alias.empty())
                                throw runtime_error("unsupported ARM64 local typedef attributes");
                        }
                        if (t == ARM_INVALID || name == UINT32_MAX || (decl.peek() != TK_SEMI && decl.peek() != TK_COMMA))
                            throw runtime_error("unsupported ARM64 local typedef at byte " + std::to_string(ts.d_off[k]));
                        local_aliases.push_back({spelling(ts,name),t,ts.d_match[scope],item.align});
                    } while (decl.take(TK_COMMA));
                    refs[directive].upper = decl.pos;
                    k = decl.pos-1;
                    flow = true;
                    continue;
                }
                // Intern the inner dimension of a local matrix using the same
                // row type used for file-scope objects and struct members.
                if (op == TK_LBRACK && k > body+2 && ts.d_kind[k-1] == TK_RBRACK &&
                    ts.d_match[k-1] > body+2 && ts.d_match[k-1] < k && ts.d_match[k] < j) {
                    uint32_t id = ts.d_match[k-1]-1;
                    ArmParser row{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
                    row.plain_char = plain_char;
                    uint32_t t = local_type(id);
                    if (t != ARM_INVALID && t != ARM_VOID && ts.d_kind[id] == TK_IDENT) {
                        row.host_aliases = &aliases;
                        row.host_tags = &tags;
                        row.pos = k+1;
                        row.end = ts.d_match[k]+1;
                        while (row.end < j && ts.d_kind[row.end] == TK_LBRACK &&
                               ts.d_match[row.end] > row.end && ts.d_match[row.end] < j)
                            row.end = ts.d_match[row.end]+1;
                        t = row_type(row,t,0,false,true);
                        if (t != ARM_INVALID && row.pos == row.end) {
                            refs.push_back({k,ARM_ALIAS,t,row.end});
                            flow = true;
                            k = row.end-1;
                            continue;
                        }
                    }
                }
                if (op == TK_LBRACK && k > body+2 &&
                    (ts.d_kind[k-1] == TK_IDENT || arm_type_start(ts.d_kind[k-1])) &&
                    ts.d_match[k] > k+2 && ts.d_match[k] < j) {
                    if (arm_type_start(ts.d_kind[k-1]) || ts.d_kind[k-2] == TK_RBRACE ||
                        (ts.d_kind[k-1] == TK_IDENT && (aliases.count(spelling(ts,k-1)) ||
                         local_type(k-1) != ARM_INVALID))) {
                        ArmParser bound{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
                        bound.plain_char = plain_char;
                        bound.host_aliases = &aliases;
                        bound.host_tags = &tags;
                        bound.pos = k+1;
                        bound.end = ts.d_match[k];
                        uint64_t count;
                        if (integer_expr(bound,count) && bound.pos == bound.end && count <= UINT32_MAX) {
                            refs.push_back({k,ARM_EVAL,uint32_t(count),bound.end});
                            k = bound.end;
                            flow = true;
                            continue;
                        }
                    }
                }
                if (op == TK_ENUM && k+1 < j) {
                    uint32_t open = k+1+(ts.d_kind[k+1] == TK_IDENT);
                    if (open < j && ts.d_kind[open] == TK_LBRACE) {
                        uint32_t scope = k, close = ts.d_match[open];
                        while (scope > body && (ts.d_kind[scope] != TK_LBRACE || ts.d_match[scope] < k)) --scope;
                        if (close <= open || close+1 >= j)
                            throw runtime_error("invalid ARM64 enum statement");
                        block_enum(open,close,scope);
                        refs.push_back({k,ARM_EVAL,0,close+1});
                        k = close;
                        flow = true;
                        continue;
                    }
                }
                if ((op == TK_STRUCT || op == TK_UNION) && k+2 < j && ts.d_kind[k+1] == TK_IDENT &&
                    ts.d_kind[k+2] == TK_SEMI && (ts.d_kind[k-1] == TK_LBRACE || ts.d_kind[k-1] == TK_SEMI)) {
                    refs.push_back({k,ARM_EVAL,0,k+2});
                    ++k;
                    flow = true;
                    continue;
                }
                if ((op == TK_STRUCT || op == TK_UNION) && k+1 < j && ts.d_kind[k+1] == TK_LBRACE) {
                    uint32_t close = ts.d_match[k+1];
                    if (close <= k+1 || close+1 >= j) throw runtime_error("invalid ARM64 anonymous record");
                    Tag layout{k,k+1,close+1,pack,UINT32_MAX};
                    auto type = build_layout(ts,layout);
                    if (type == ARM_INVALID) throw runtime_error("unsupported ARM64 anonymous record at byte " + std::to_string(ts.d_off[k]));
                    refs.push_back({k,ARM_ALIAS,type,0});
                    k = close;
                    flow = true;
                    continue;
                }
                if ((op == TK_STRUCT || op == TK_UNION) && k+2 < j && ts.d_kind[k+1] == TK_IDENT &&
                    ts.d_kind[k+2] == TK_LBRACE) {
                    uint32_t close = ts.d_match[k+2];
                    if (close <= k+2 || close+1 >= j)
                        throw runtime_error("invalid ARM64 local record");
                    uint32_t scope = k;
                    while (scope > body && (ts.d_kind[scope] != TK_LBRACE || ts.d_match[scope] < k)) --scope;
                    Tag object{k,k+2,close+1,pack,UINT32_MAX};
                    auto type = block_record(object,ts.d_match[scope]);
                    if (type == ARM_INVALID) throw runtime_error("unsupported ARM64 local record");
                    refs.push_back({k+1, ARM_ALIAS, type, 0});
                    k = close;
                    flow = true;
                    continue;
                }
                if (op == TK_LPAREN && k+2 < j && (ts.d_kind[k+1] == TK_STAR || ts.d_kind[k+1] == TK_ATTRIBUTE) &&
                    ts.d_match[k] > k && ts.d_match[k]+1 < j && (ts.d_kind[ts.d_match[k]+1] == TK_LPAREN ||
                    ts.d_kind[ts.d_match[k]+1] == TK_LBRACK)) {
                    uint32_t base = local_type(k);
                    if (base != ARM_INVALID) {
                        ArmEmitter<ArmFlowCode> decl{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
                        decl.plain_char = plain_char;
                        decl.host_aliases = &aliases;
                        decl.host_tags = &tags;
                        decl.pos = k;
                        decl.end = j;
                        uint32_t count = 0, name;
                        uint32_t t = callback_object(decl,base,name,0,&count);
                        if (t != ARM_INVALID) {
                            refs.push_back({k,ARM_ALIAS,t,decl.pos});
                            if (count && name != UINT32_MAX)
                                refs.push_back({name+1,ARM_EVAL,count,decl.pos});
                            flow = true;
                        }
                    }
                }
                if (op == TK_BUILTIN_CONSTANT_P || op == TK_BUILTIN_CHOOSE_EXPR) {
                    if (k+1 >= j || ts.d_kind[k+1] != TK_LPAREN || ts.d_match[k+1] >= j)
                        throw runtime_error("invalid ARM64 constant query");
                    uint32_t close = ts.d_match[k+1];
                    ArmParser query{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
                    query.plain_char = plain_char;
                    query.host_aliases = &aliases;
                    query.host_tags = &tags;
                    query.pos = k+2;
                    query.end = close;
                    Constant value = 0;
                    if (query.pos >= close) throw runtime_error("empty ARM64 constant query");
                    bool known = integer_expr(query,value);
                    if (op == TK_BUILTIN_CHOOSE_EXPR) {
                        if (!known || !query.take(TK_COMMA)) throw runtime_error("expected ARM64 constant choice");
                        refs.push_back({k,ARM_EVAL,uint32_t(value != 0),query.pos});
                        k = query.pos-1;
                    } else {
                        refs.push_back({k,ARM_EVAL,uint32_t(known && query.pos == close),close+1});
                        k = close;
                    }
                    flow = true;
                    continue;
                }
                if (op == TK_CASE && k+2 < j && ts.d_kind[k+2] != TK_COLON) {
                    ArmParser label{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
                    label.plain_char = plain_char;
                    label.host_aliases = &aliases;
                    label.host_tags = &tags;
                    label.pos = k+1;
                    label.end = j;
                    uint64_t lo, hi;
                    if (!integer_expr(label,lo))
                        throw runtime_error("unsupported ARM64 case expression at byte " + std::to_string(ts.d_off[k]));
                    hi = lo;
                    if ((label.take(TK_ELLIPSIS) && !integer_expr(label,hi)) || label.peek() != TK_COLON)
                        throw runtime_error("invalid ARM64 case range at byte " + std::to_string(ts.d_off[k]));
                    // The second endpoint also records the outer colon. A
                    // conditional expression can contain an earlier one.
                    refs.push_back({k,ARM_CASE,uint32_t(lo),uint32_t(lo>>32)});
                    refs.push_back({label.pos,ARM_CASE,uint32_t(hi),uint32_t(hi>>32)});
                    k = label.pos;
                    continue;
                }
                if (op == TK_ATTRIBUTE && k+3 < j && ts.d_kind[k+1] == TK_LPAREN &&
                    (spelling(ts,k+3) == "aligned" || spelling(ts,k+3) == "__aligned__")) {
                    // Don't register aligned(N) as a call target.
                    ArmAttributes attr;
                    k = attr.parse(ts,k,j,*this)-1;
                    flow = true;
                    continue;
                }
                if (op == TK_ATTRIBUTE && k+6 < j && ts.d_kind[k+1] == TK_LPAREN &&
                    ts.d_kind[k+2] == TK_LPAREN && ts.d_match[k+1] == k+5 &&
                    (spelling(ts,k+3) == "fallthrough" || spelling(ts,k+3) == "__fallthrough__") && ts.d_kind[k+6] == TK_SEMI) {
                    refs.push_back({k,ARM_EVAL,0,k+6});
                    k += 5;
                    flow = true;
                    continue;
                }
                if (op == TK_ASM) {
                    uint32_t open = k+1;
                    while (open < j && (ts.d_kind[open] == TK_VOLATILE || ts.d_kind[open] == TK_GOTO ||
                                        ts.d_kind[open] == TK_INLINE)) ++open;
                    if (open >= j || ts.d_kind[open] != TK_LPAREN || ts.d_match[open] <= open ||
                        ts.d_match[open] >= j) throw runtime_error("invalid ARM64 inline assembly");
                    for (uint32_t h = open+1; h < ts.d_match[open]; ++h) {
                        // Constraint immediates can include enum arithmetic
                        // and offsetof. Reuse the constant expression pass.
                        if (ts.d_kind[h] == TK_STR && ts.d_len[h] == 3 && h+1 < ts.d_match[open] &&
                            ts.d_kind[h+1] == TK_LPAREN && (ts.d_src[ts.d_off[h]+1] == 'i' ||
                            ts.d_src[ts.d_off[h]+1] == 'I')) {
                            ArmParser q{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
                            q.plain_char = plain_char;
                            q.host_aliases = &aliases;
                            q.host_tags = &tags;
                            q.file_objects = &ts;
                            q.pos = h+2;
                            q.end = ts.d_match[h+1];
                            for (uint32_t a = q.pos; a < q.end; ++a)
                                if (ts.d_kind[a] == TK_IDENT) record_type(ts,a);
                            uint64_t value;
                            if (!integer_expr(q,value) || q.pos != q.end || value > 65535)
                                throw runtime_error("invalid ARM64 assembly immediate");
                            refs.push_back({h+2,ARM_EVAL,uint32_t(value),q.end});
                            h = q.end;
                        } else if (ts.d_kind[h] == TK_IDENT && !type_ref(h)) {
                            auto it = global_names.find(spelling(ts,h));
                            if (it == global_names.end()) continue;
                            const auto& g = globals[it->second];
                            if (g.count && !g.attrs.tls && !g.block_import)
                                refs.push_back({h,it->second,g.type | ARM_ARRAY,g.count});
                        }
                    }
                    k = ts.d_match[open];
                    flow = true;
                    continue;
                }
                // A block prototype shares the linked function's ABI, but
                // does not introduce a file-scope declaration of its name.
                if ((op == TK_EXTERN || arm_type_start(op) ||
                     (op == TK_IDENT && aliases.count(spelling(ts,k)))) &&
                    (ts.d_kind[k-1] == TK_LBRACE || ts.d_kind[k-1] == TK_SEMI || ts.d_kind[k-1] == TK_RBRACE)) {
                    uint32_t begin = k + (op == TK_EXTERN), id = begin;
                    while (id < j && (arm_type_start(ts.d_kind[id]) || ts.d_kind[id] == TK_STAR ||
                           (id == begin && ts.d_kind[id] == TK_IDENT && aliases.count(spelling(ts,id))))) {
                        if ((ts.d_kind[id] == TK_STRUCT || ts.d_kind[id] == TK_UNION || ts.d_kind[id] == TK_ENUM)
                            && id+1 < j && ts.d_kind[id+1] == TK_IDENT) ++id;
                        ++id;
                    }
                    if (id > begin && id+1 < j && ts.d_kind[id] == TK_IDENT && ts.d_kind[id+1] == TK_LPAREN &&
                        ts.d_match[id+1] > id+1 && ts.d_match[id+1] < j-1 && ts.d_kind[ts.d_match[id+1]+1] == TK_SEMI) {
                        uint32_t scope = k, semi = ts.d_match[id+1]+1;
                        while (scope > body && (ts.d_kind[scope] != TK_LBRACE || ts.d_match[scope] < k)) --scope;
                        declare_pending();
                        auto key = spelling(ts,id);
                        auto it = symbols.find(key);
                        auto prior = it == symbols.end() ? UINT32_MAX : it->second.declared;
                        declare(ts,begin,semi+1,UINT32_MAX,false,false,false);
                        if (!symbols.count(key)) throw runtime_error("unsupported block prototype");
                        symbols.at(key).declared = prior;
                        if (prior == UINT32_MAX) block_prototypes[key].push_back({id,ts.d_match[scope]});
                        refs.push_back({k,ARM_EVAL,ARM_INVALID,semi});
                        k = semi;
                        flow = true;
                        continue;
                    }
                }
                if (op == TK_EXTERN) {
                    // Share the Mach-O import with any later file-scope
                    // declaration. Only the block binding is visible now.
                    uint32_t scope = k, begin = k+1;
                    while (scope > body && (ts.d_kind[scope] != TK_LBRACE || ts.d_match[scope] < k)) --scope;
                    while (k < ts.d_match[scope] && ts.d_kind[k] != TK_SEMI) {
                        if (ts.d_kind[k] == TK_COMMA || ts.d_kind[k] == TK_ASSIGN) break;
                        ++k;
                    }
                    if (k <= begin || k >= ts.d_match[scope] || ts.d_kind[k] != TK_SEMI ||
                        ts.d_kind[k-1] != TK_IDENT) throw runtime_error("unsupported block extern declaration at byte " + std::to_string(ts.d_off[begin]));
                    auto name = spelling(ts,k-1);
                    auto old = global_names.find(name);
                    bool scoped = old == global_names.end() || globals[old->second].block_import;
                    variable(ts,begin,k+1,false,true,false,ARM_INVALID,0,{});
                    auto found = global_names.find(name);
                    if (found == global_names.end()) throw runtime_error("expected block extern object");
                    auto& g = globals[found->second];
                    g.block_import = scoped;
                    refs.push_back({k-1,found->second,g.type | (g.count ? ARM_ARRAY : ARM_LVALUE),k+1});
                    statics.push_back({name,refs.back(),ts.d_match[scope]});
                    flow = true;
                    continue;
                }
                if (op == TK_STATIC || op == TK_THREAD) {
                    // The device manages lexical scopes. Record each use of
                    // static storage here so it has a relocation slot, even
                    // when a nested automatic variable shadows the name.
                    uint32_t scope = k;
                    while (scope > body && (ts.d_kind[scope] != TK_LBRACE || ts.d_match[scope] < k)) --scope;
                    uint32_t past = ts.d_match[scope];
                    auto first = refs.size();
                    auto begin = k+1;
                    ArmAttributes storage;
                    if (op == TK_THREAD || (begin < past && ts.d_kind[begin] == TK_THREAD)) {
                        if (begin >= past || ts.d_kind[begin] != (op == TK_THREAD ? TK_STATIC : TK_THREAD))
                            throw runtime_error("expected static thread-local declaration");
                        storage.tls = true;
                        ++begin;
                    }
                    uint32_t head = begin;
                    while (head < past && arm_qualifier(ts.d_kind[head])) ++head;
                    uint32_t type = ARM_INVALID, after = 0;
                    // C permits a storage class after the type (unsigned static n).
                    if (op == TK_STATIC && k > body+1 && arm_type_start(ts.d_kind[k-1])) {
                        ArmParser specifier{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
                        specifier.plain_char = plain_char;
                        specifier.pos = k-1;
                        specifier.end = k;
                        type = arm_specifier(specifier);
                        if (type != ARM_INVALID) after = begin;
                    }
                    uint32_t open = head+1;
                    if (open < past && ts.d_kind[open] == TK_IDENT) ++open;
                    if (open < past && (ts.d_kind[head] == TK_STRUCT || ts.d_kind[head] == TK_UNION) &&
                        ts.d_kind[open] == TK_LBRACE) {
                        after = ts.d_match[open]+1;
                        if (after <= open || after >= past) throw runtime_error("invalid ARM64 static layout");
                        Tag object{head,open,after,pack,UINT32_MAX};
                        type = block_record(object,past);
                        if (type == ARM_INVALID) throw runtime_error("unsupported ARM64 static layout");
                        k = after;
                    } else if (head+1 < past && (ts.d_kind[head] == TK_STRUCT || ts.d_kind[head] == TK_UNION) &&
                               ts.d_kind[head+1] == TK_IDENT) {
                        for (auto it = local_tags.rbegin(); it != local_tags.rend(); ++it) {
                            if (k >= it->end || it->name != spelling(ts,head+1)) continue;
                            type = it->type;
                            after = head+2;
                            break;
                        }
                    }
                    while (k < past && ts.d_kind[k] != TK_SEMI) ++k;
                    if (k == past) throw runtime_error("unterminated ARM64 static declaration");
                    // Earlier block statics are also address constants. Add
                    // only live declarations while parsing this initializer.
                    std::vector<std::pair<std::string_view,uint32_t>> saved;
                    for (auto& v : statics) {
                        if (begin >= v.end) continue;
                        auto slot = global_names.emplace(v.name,v.ref.index);
                        saved.emplace_back(v.name,slot.second ? UINT32_MAX : slot.first->second);
                        slot.first->second = v.ref.index;
                    }
                    variable(ts, begin, k+1, true, false, true, type, after,storage);
                    for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
                        if (it->second == UINT32_MAX) global_names.erase(it->first);
                        else global_names[it->first] = it->second;
                    }
                    for (size_t n = first; n < refs.size(); ++n) {
                        if (refs[n].index == ARM_LABEL) continue;
                        statics.push_back({spelling(ts, refs[n].token), refs[n], past});
                    }
                    flow = true;
                    continue;
                }
                if (op == TK_IDENT && !statics.empty()) {
                    while (!statics.empty() && k >= statics.back().end) statics.pop_back();
                    auto it = std::find_if(statics.rbegin(), statics.rend(), [&](const Static& v) {
                        return v.name == spelling(ts, k);
                    });
                    if (it != statics.rend()) {
                        tls_uses += globals[it->ref.index].attrs.tls;
                        refs.push_back({k, it->ref.index, it->ref.type, globals[it->ref.index].count});
                        if (ts.d_kind[k+1] == TK_LPAREN) { call_tokens.push_back(k); ++calls; }
                        continue;
                    }
                }
                if (op == TK_IDENT && ts.d_len[k] == 8 && spelling(ts, k) == "__func__") {
                    if (func_string == UINT32_MAX) {
                        uint32_t paren = start;
                        while (paren < body && ts.d_kind[paren] != TK_LPAREN) ++paren;
                        if (paren == start || paren == body) throw runtime_error("missing function name");
                        auto name = spelling(ts, paren-1);
                        Global g{};
                        g.name = ".func." + std::to_string(definitions.size());
                        g.type = plain_char;
                        g.section = MachImage::constants;
                        g.local = g.initialized = true;
                        g.bytes.assign(name.begin(), name.end());
                        g.bytes.push_back(0);
                        g.count = g.bytes.size();
                        func_string = globals.size();
                        globals.push_back(std::move(g));
                    }
                    refs.push_back({k, func_string, plain_char | ARM_ARRAY, globals[func_string].count});
                    flow = true;
                    continue;
                }
                if (arm_bits_builtin(op) || arm_overflow_builtin(op) || op == TK_GENERIC || op == TK_BUILTIN_TYPES_COMPAT ||
                    (plain_char == ARM_UCHAR && (op == TK_CHAR ||
                     (op == PENDING_LITERAL && ts.d_src[ts.d_off[k]] == '\''))) || op == TK_BUILTIN_OFFSETOF || op == TK_BUILTIN_INF || op == TK_BUILTIN_NAN ||
                    op == TK_EXTENSION || op == TK_LBRACE || op == TK_INC || op == TK_DEC || op == TK_QUEST || op == TK_BUILTIN_OBJ_SIZE || op == TK_BUILTIN_EXPECT ||
                    (op >= TK_ASSIGN && op <= TK_OR_ASSIGN) ||
                    (op >= TK_BUILTIN_BSWAP16 && op <= TK_BUILTIN_BSWAP64) ||
                    op == TK_BUILTIN_RET_ADDR || op == TK_BUILTIN_FRAME_ADDR || op == TK_BUILTIN_ALLOCA ||
                    op == TK_BUILTIN_EXTRACT_RET || op == TK_BUILTIN_PREFETCH || op == TK_ALIGNOF ||
                    op == TK_LAND || op == TK_LOR || op == TK_LBRACK || op == TK_SIZEOF ||
                    arm_type_start(op) || (op == TK_SEMI && k+1 != j)) flow = true;
                if ((op == TK_CHAR || op == PENDING_LITERAL) && ts.d_src[ts.d_off[k]] == 'u') flow = true;
                if (!flow && (op == TK_INT || op == PENDING_LITERAL)) {
                    char c = ts.d_src[ts.d_off[k]+ts.d_len[k]-1];
                    if (ts.d_len[k] >= 10 || c == 'l' || c == 'L') flow = true;
                }
                if (op == TK_IDENT && ts.d_len[k] == 8 &&
                    (spelling(ts,k) == "__real__" || spelling(ts,k) == "__imag__")) {
                    flow = true;
                    continue;
                }
                if (op == TK_IDENT && !enumerators.empty()) {
                    auto e = enumerators.find(spelling(ts,k));
                    if (e != enumerators.end()) {
                        auto value = e->second;
                        bool uns = value > 0x7fffffffu && value <= 0xffffffffu;
                        refs.push_back({k, ARM_ENUM, uns ? ARM_UINT : ARM_INT, uint32_t(value)});
                        flow = true;
                        continue;
                    }
                }
                if (type_ref(k)) {
                    flow = true;
                    if (refs.back().type == ARM_ATOMIC_SPEC) continue;
                    // A result typedef in a pointer declarator is not a call.
                    if (ts.d_kind[k+1] == TK_LPAREN && k+2 < j && ts.d_kind[k+2] == TK_STAR) continue;
                }
                if (op == TK_FLOAT || op == PENDING_LITERAL) {
                    auto text = spelling(ts,k);
                    auto v = arm_real(text);
                    if (cx && v.type == ARM_INVALID) v = arm_imaginary(text);
                    if (v.type != ARM_INVALID) {
                        refs.push_back({k, uint32_t(v.value), v.type, uint32_t(v.value >> 32)});
                        flow = true;
                    }
                }
                if (op == TK_STR) {
                    uint32_t token = k;
                    auto index = string_literal(ts, k, j);
                    refs.push_back({token, index, globals[index].type | ARM_ARRAY, globals[index].count});
                    --k;
                    flow = true;
                } else if (op == TK_IDENT && !global_names.empty()) {
                    auto found = global_names.find(spelling(ts, k));
                    if (found != global_names.end() && !globals[found->second].block_import) {
                        auto& g = globals[found->second];
                        tls_uses += g.attrs.tls;
                        auto t = g.type | (g.count ? ARM_ARRAY : ARM_LVALUE);
                        refs.push_back({k, found->second, t, g.count});
                        flow = true;
                    }
                }
                bool address = op == TK_IDENT && (ts.d_kind[k-1] == TK_AMP ||
                                 (function_id != UINT32_MAX && ts.d_kind[k+1] != TK_LPAREN &&
                                  spelling(ts,k) == spelling(ts,function_id)) ||
                                 (ts.d_kind[k-1] == TK_LPAREN && k+2 < j &&
                                  ts.d_kind[k+1] == TK_RPAREN && ts.d_kind[k+2] == TK_LPAREN));
                if (address && !registered) {
                    declare_pending();
                    for (uint32_t h = start; h+1 < body; ++h) {
                        if (ts.d_kind[h] != TK_IDENT || ts.d_kind[h+1] != TK_LPAREN) continue;
                        if (spelling(ts,h) == spelling(ts,k)) {
                            declare(ts,start,j+1,uint32_t(definitions.size()),local,false,attrs.terminal);
                            registered = true;
                        }
                        break;
                    }
                }
                if (op == TK_IDENT && ts.d_kind[k+1] != TK_LPAREN && (!callbacks.empty() || address)) {
                    declare_pending();
                    auto found = symbols.find(spelling(ts, k));
                    if (found != symbols.end()) {
                        uint32_t t = callback_type(found->second.type);
                        if (t == ARM_INVALID && ts.d_kind[k-1] != TK_DOT && ts.d_kind[k-1] != TK_ARROW)
                            t = intern_callback(found->second.type);
                        if (t != ARM_INVALID) {
                            refs.push_back({k, ARM_FUNCTION | k, t, 0});
                            flow = true;
                        }
                    }
                }
                if (arm_memory_builtin(op)) {
                    if (ts.d_kind[k+1] != TK_LPAREN) throw runtime_error("expected memory builtin arguments");
                    auto key = callee(ts,k);
                    constexpr uint16_t ptr = ARM_VOID + ARM_PTR;
                    ArmPrototype type{3,ptr,0,{ptr,ptr,ARM_ULONG}};
                    if (op == TK_BUILTIN_MEMSET) type.args[1] = ARM_INT;
                    if (op == TK_BUILTIN_MEMCMP) type.result = ARM_INT;
                    if (op == TK_BUILTIN_STRLEN) type = ArmPrototype{1,ARM_ULONG,0,{uint16_t(plain_char+ARM_PTR)}};
                    symbols.emplace(key,ArmSignature{type,k-1,UINT32_MAX,false});
                    flow = true;
                    call_tokens.push_back(k);
                    ++calls;
                } else if (op == TK_IDENT && ts.d_kind[k+1] == TK_LPAREN && ts.d_kind[k-1] != TK_DOT && ts.d_kind[k-1] != TK_ARROW) {
                    if (special_builtin(spelling(ts,k))) flow = true;
                    if (ts.d_src[ts.d_off[k]] == 'v' && aliases.count("__gpucc_neon_header") &&
                        neon_call(ts,k)) {
                        flow = true;
                        if (arm_neon_immediate(symbols.at(spelling(ts,k)).neon)) {
                            uint32_t close = ts.d_match[k+1], arg = close;
                            if (close <= k+1 || close >= j) throw runtime_error("invalid ARM64 NEON call");
                            while (arg > k+2 && ts.d_kind[arg-1] != TK_COMMA) {
                                auto prev = ts.d_kind[--arg];
                                if (prev == TK_RPAREN || prev == TK_RBRACK || prev == TK_RBRACE)
                                    arg = ts.d_match[arg];
                            }
                            if (arg > k+2 && arg+1 < close) neon_constants.push_back({arg,close});
                        }
                    }
                    // Some SDK macros emit checked memory operations directly
                    // without declaring the libc entry point in the header.
                    if (ts.d_len[k] == 15 && spelling(ts,k) == "__builtin_bzero") {
                        constexpr uint16_t ptr = ARM_VOID + ARM_PTR;
                        ArmPrototype type{2,ARM_VOID,0,{ptr,ARM_ULONG}};
                        symbols.emplace("bzero",ArmSignature{type,k-1,UINT32_MAX,false});
                        flow = true;
                    }
                    if (ts.d_len[k] >= 20 && ts.d_src[ts.d_off[k]] == '_') {
                        auto key = callee(ts, k);
                        if ((key == "__strlcat_chk" || key == "__strlcpy_chk") &&
                            key.size() != ts.d_len[k] && !symbols.count(key)) {
                            uint16_t ptr = uint16_t(plain_char+ARM_PTR);
                            ArmPrototype type{4,ARM_ULONG,0,{ptr,ptr,ARM_ULONG,ARM_ULONG}};
                            symbols.emplace(key, ArmSignature{type,k-1,UINT32_MAX,false});
                        }
                        bool string = key == "__strcpy_chk" || key == "__strncpy_chk" ||
                                      key == "__strcat_chk" || key == "__strncat_chk";
                        if ((key == "__memcpy_chk" || key == "__memset_chk" || key == "__memmove_chk" || string) &&
                            key.size() != ts.d_len[k] && !symbols.count(key)) {
                            constexpr uint8_t ptr = ARM_VOID + ARM_PTR;
                            uint8_t second = key == "__memset_chk" ? uint8_t(ARM_INT) : ptr;
                            ArmPrototype type{4, ptr, 0, {ptr,second,ARM_ULONG,ARM_ULONG}};
                            if (string) {
                                uint16_t str = uint16_t(plain_char + ARM_PTR);
                                bool bounded = key == "__strncpy_chk" || key == "__strncat_chk";
                                type = ArmPrototype{uint16_t(bounded ? 4 : 3),str,0,
                                                    {str,str,ARM_ULONG,ARM_ULONG}};
                            }
                            symbols.emplace(key, ArmSignature{type,k-1,UINT32_MAX,false});
                        }
                    }
                    if (!callbacks.empty() && !symbols.count(spelling(ts, k))) flow = true;
                    call_tokens.push_back(k);
                    ++calls;
                    if (k != body+2 || ts.d_match[k+1]+2 != j) flow = true;
                }
            }
            restore_enums(j);
            need_types |= calls != 0;
            definitions.push_back({{start, j+1}, body, 0, flow, local, calls,
                                   ref_start, uint32_t(refs.size()-ref_start)});
            definitions.back().tls_uses = tls_uses;
            definitions.back().extended_math = cx || (wide && memchr(ts.d_kind+start,TK_INT128,j-start));
            if (attributed || attrs.hidden || attrs.terminal) {
                attributes.push_back(attrs);
                definitions.back().attributes = uint32_t(attributes.size());
            }
            if (registered) ++declared;
            if (!callbacks.empty()) declare_pending();
            if (flow) ++statements;
            else ++leaves;
            start = j+1;
        }
    }
    if (start != end || (definitions.empty() && globals.empty() && assembly.empty() && aliases.empty()))
        throw runtime_error("arm64-darwin expects object or function definitions");
    gap(td.pp_off + td.pp_len,true);
    // Pointers have a known layout even when their referenced structure
    // is declared later (or contains a pointer back to the same type).
    for (size_t n = 0; n < incomplete.size(); ++n) {
        auto patch = incomplete[n];
        uint32_t k = patch.token;
        auto& map = ts.d_kind[k-1] != TK_UNION && ts.d_kind[k-1] != TK_STRUCT ? alias_records : layouts;
        auto found = map.find(spelling(ts,k));
        if (found == map.end()) continue;
        auto t = build_layout(ts,sources.at(found->second));
        if (t == ARM_INVALID) continue;
        auto& field = fields[records[patch.record].first_field+patch.field];
        for (auto pt = field.type; pt >= ARM_PTR; pt -= ARM_PTR) {
            if (!arm_deeper(t)) throw runtime_error("ARM64 pointer depth exceeded");
            t = arm_pointer_to(t);
        }
        field.type = t;
    }
    // Pure arithmetic requires no host type pass. Declarations are also
    // needed to distinguish signed and unsigned results of nested calls.
    if (need_types || !symbols.empty() || !global_names.empty()) {
        symbols.reserve(definitions.size() + symbols.size());
        declare_pending();
        for (auto& pair : symbols) {
            auto& sig = pair.second;
            if (sig.symbol == UINT32_MAX) continue;
            auto& def = definitions[sig.symbol];
            def.local = sig.local;
            auto hook = hooks.empty() ? hooks.end() : hooks.find(pair.first);
            if (sig.hidden || hook != hooks.end()) {
                if (!def.attributes) {
                    attributes.emplace_back();
                    def.attributes = uint32_t(attributes.size());
                }
                auto& attr = attributes[def.attributes-1];
                attr.hidden |= sig.hidden;
                if (hook != hooks.end()) {
                    if (sig.type.result != ARM_VOID || sig.type.arity || sig.type.variadic)
                        throw runtime_error("ARM64 initializer must have type void (void)");
                    attr.lifetime = hook->second;
                }
            }
        }
        // A tail call can reuse the caller's frame only if no conversion
        // is required across the narrow/wide register boundary.
        for (auto& def : definitions) {
            if (def.flow || !def.calls) continue;
            auto& type = resolve(ts, def.body+2).type;
            if (type.result > ARM_UINT || type.arity > 8 || type.variadic ||
                std::any_of(type.args, type.args+type.arity, [](uint16_t t){ return t > ARM_UINT; })) {
                def.flow = true;
                --leaves;
                ++statements;
            }
        }
    }
    for (size_t i = 0; i < alias_symbols.size(); ++i) {
        const auto& a = alias_symbols[i];
        auto alias = symbols.find(a.name), target = symbols.find(a.target);
        if (alias == symbols.end() || target == symbols.end() || alias->second.symbol != UINT32_MAX ||
            target->second.symbol >= definitions.size()) throw runtime_error("invalid ARM64 function alias");
        const auto& x = alias->second.type;
        const auto& y = target->second.type;
        if (x.result != y.result || x.arity != y.arity || x.variadic != y.variadic ||
            memcmp(x.args,y.args,x.arity*sizeof(x.args[0])))
            throw runtime_error("incompatible ARM64 function alias");
        alias->second.symbol = uint32_t(definitions.size()+i);
    }
    plan.records = records.size();
    plan.fields = fields.size();
    plan.targets = callbacks.size();
    if (statements) {
        // SDK headers mention 128-bit fields in otherwise unused tags.
        // Reserve extra arithmetic words only for materialized wide types.
        bool active = false;
        if (wide) {
            auto pair = [](uint32_t t) {
                if (t < ARM_RECORD) return false;
                uint32_t base = (t-ARM_RECORD)%ARM_RECORD_LIMIT;
                return base < 2 || base == ARM_ATOMIC_I128-ARM_RECORD || base == ARM_ATOMIC_U128-ARM_RECORD;
            };
            for (const auto& item : aliases) active |= pair(item.second.type);
            for (const auto& g : globals) active |= pair(g.type);
            for (const auto& item : symbols) {
                const auto& proto = item.second.type;
                active |= pair(proto.result);
                for (uint32_t i = 0; i < proto.arity; ++i) active |= pair(proto.args[i]);
            }
            for (const auto& layout : records)
                for (uint32_t i = 0; i < layout.count; ++i) active |= pair(fields[layout.first_field+i].type);
        }
        for (auto& def : definitions) {
            def.extended_math |= active;
            if (def.flow) plan.append({def.calls, def.bindings+def.extra_sites(), def.capacity()});
        }
    }
}

// The delimiter index identifies runs of consecutive braced labels
// without scanning their statements. Keep ordinary functions on a
// single lane and bound how much prefix work each lane repeats.
void ArmUnit::find_blocks(const TokenStreamSoA& ts, const Definition& def, uint32_t first_call) {
    const auto* kind = ts.d_kind;
    auto label_end = [&](uint32_t start) {
        uint32_t i = start;
        bool label = false;
        while (i+2 < def.range.end) {
            if (kind[i] == TK_SEMI) { ++i; continue; }
            if ((kind[i] == TK_BREAK || kind[i] == TK_CONTINUE) && kind[i+1] == TK_SEMI) {
                i += 2;
                continue;
            }
            if ((kind[i] == TK_IDENT || kind[i] == TK_DEFAULT) && kind[i+1] == TK_COLON) i += 2;
            else if (kind[i] == TK_CASE && kind[i+2] == TK_COLON) i += 3;
            else break;
            label = true;
        }
        return label && i < def.range.end && kind[i] == TK_LBRACE ? i : 0u;
    };
    auto if_body = [&](uint32_t start) {
        if (start+2 >= def.range.end || kind[start] != TK_IF || kind[start+1] != TK_LPAREN) return 0u;
        uint32_t i = ts.d_match[start+1]+1;
        return i < def.range.end && kind[i] == TK_LBRACE ? i : 0u;
    };
    uint32_t limit = def.range.first+2048;
    for (uint32_t i = def.body+1; i < limit; ++i) {
        bool chain = kind[i] == TK_IF;
        if (!chain && kind[i-1] != TK_LBRACE && kind[i-1] != TK_SEMI) continue;
        uint32_t anchor = chain ? if_body(i) : label_end(i);
        if (!anchor) continue;
        uint32_t call = 0, binding = 0, end = anchor;
        auto saved = blocks.size();
        for (uint32_t open = anchor; open;) {
            end = ts.d_match[open]+1;
            while (call < def.calls && call_tokens[first_call+call] < open) ++call;
            while (binding < def.bindings && refs[def.refs+binding].token < open) ++binding;
            blocks.push_back({def.index,anchor,open,end,call,binding});
            open = chain ? (kind[end] == TK_ELSE ? if_body(end+1) : 0u) : label_end(end);
        }
        if (blocks.size()-saved >= 8 && end-anchor >= def.tokens()/2) return;
        blocks.resize(saved);
    }
}

// Select candidate cuts using delimiter links. The shader must parse
// the complete interval, leave no pending control and restore the live
// locals before its owner can use the result. Never split an else from
// its if. The owner handles any ambiguous or unsupported boundaries.
void ArmUnit::find_statements(const TokenStreamSoA& ts, const Definition& def, uint32_t first_call, const ArmSyntax* syntax) {
    const auto* kind = ts.d_kind;
    uint32_t end = def.range.end-1;
    uint32_t limit = def.range.first+std::min(1024u,def.tokens()/4);
    uint32_t budget = std::max(16u,def.tokens()/512);
    struct Range { uint32_t begin, end; };
    uint32_t mode = ARM_LIST;
    std::vector<Range> best, cuts;
    uint32_t score = 0;
    // A single oversized statement would still determine the runtime.
    auto finish = [&] {
        if (cuts.size() >= 4) {
            uint32_t total = 0, largest = 0;
            for (auto part : cuts) {
                total += part.end-part.begin;
                largest = std::max(largest,part.end-part.begin);
            }
            if (total-largest >= def.tokens()/2 && total-largest > score) {
                score = total-largest;
                best.swap(cuts);
            }
        }
        cuts.clear();
    };
    for (uint32_t open = def.body; open < limit; ++open) {
        if (kind[open] != TK_LBRACE || kind[open-1] == TK_ASSIGN || ts.d_match[open] > end ||
            ts.d_match[open] < open+def.tokens()/2) continue;
        auto close = ts.d_match[open];
        uint32_t chunk = open+1, start = chunk;
        bool cases = false;
        for (uint32_t i = start; i < close; ++i) {
            // Use the GPU sibling span when it ends inside this block.
            // Case labels and incomplete candidates retain the usual walk.
            if (syntax && !cases && i == start) {
                auto past = syntax[i].span & AS_POS;
                if (past > i && past <= close) i = past-1;
            }
            if (kind[i] == TK_LPAREN || kind[i] == TK_LBRACK || kind[i] == TK_LBRACE) {
                uint32_t past = ts.d_match[i];
                if (past <= i || past >= close) break;
                i = past;
            }
            if (!cases && (kind[i] == TK_CASE || kind[i] == TK_DEFAULT)) {
                finish();
                cases = true;
                chunk = i;
            }
            if (cases) {
                // The owner checks duplicate/range labels and emits the
                // selector comparisons. Keep fallthrough in source order.
                if (kind[i] != TK_CASE && kind[i] != TK_DEFAULT) continue;
                if (i > chunk) cuts.push_back({chunk,i});
                while (i < close && kind[i] != TK_COLON && kind[i] != TK_QUEST) ++i;
                if (i >= close || kind[i] != TK_COLON) { chunk = close; break; }
                chunk = i+1;
                continue;
            }
            if ((kind[i] != TK_SEMI && kind[i] != TK_RBRACE) || kind[i+1] == TK_ELSE) continue;
            uint8_t k = kind[start];
            bool declaration = syntax && syntax[start].span ? (syntax[start].span & AS_DECL) != 0 :
                arm_declaration_start(k,start < i ? kind[start+1] : uint8_t(TK_EOF));
            if (declaration || i+1-start > def.tokens()/3) {
                finish();
                chunk = i+1;
                if (chunk >= limit) break;
            } else if (i+1-chunk >= budget || i+1 == close) {
                cuts.push_back({chunk,i+1});
                chunk = i+1;
            }
            start = i+1;
        }
        if (cases && chunk < close) cuts.push_back({chunk,close});
        finish();
        if (score > def.tokens()*3/4) break;
    }
    // A dominant arithmetic operand can occur in a return, assignment,
    // initializer, test or call. Include only entire balanced groups.
    // A comparison or shift is a safe cut only when every outer operator
    // inside the interval binds more tightly. Leave the cut operator and
    // its other operand to the owner, including any short-circuit effects.
    if (best.empty()) for (uint32_t k = def.body+1; k < limit; ++k) {
        uint8_t prev = kind[k];
        uint32_t left = ArmEmitter<ArmFlowCode>::precedence(prev);
        if (prev == TK_LPAREN) {
            auto before = kind[k-1];
            if (before != TK_IF && before != TK_WHILE && before != TK_SWITCH &&
                before != TK_FOR && before != TK_IDENT && before != TK_RPAREN) continue;
        } else if (prev != TK_RETURN && prev != TK_COMMA && prev != TK_SEMI &&
                   prev != TK_LAND && prev != TK_LOR && prev != TK_QUEST && prev != TK_COLON &&
                   !(prev >= TK_ASSIGN && prev <= TK_OR_ASSIGN) && !(left >= 4 && left <= 6)) continue;
        // A comparison or shift only owns its right operand through
        // the next equal or weaker operator. Reject a known short span
        // before walking candidate casts and checking the type grammar.
        if (syntax && left >= 4 && left <= 6 && syntax[k].link &&
            syntax[k].link-k <= 2*64-1) continue;
        uint32_t i = k+1, n = 0, depth = 0, rank = 9;
        bool operand = true;
        for (; i < end && n <= ARM_TREE_LIMIT; ++i) {
            auto op = kind[i];
            if (operand && op == TK_LPAREN) {
                auto close = ts.d_match[i];
                if (close <= i || close >= end) break;
                // A possible scalar cast immediately before a leaf.
                // Only Metal can confirm its full type and token span.
                if (close+1 < end && arm_tree_leaf(kind[close+1])) {
                    if (close == i+1) break;
                    if (close != i+2 || kind[i+1] != TK_IDENT) {
                        auto spec = i+1;
                        while (spec < close && arm_type_start(kind[spec])) ++spec;
                        if (spec != close) break;
                    }
                    i = close;
                } else if (++depth > ARM_OPERATORS) break;
                continue;
            }
            if (!operand && op == TK_RPAREN && depth) { --depth; continue; }
            if (operand) {
                if (!arm_tree_leaf(op)) break;
                ++n;
            } else {
                auto r = ArmEmitter<ArmFlowCode>::precedence(op);
                if (!r || r == 9 || (r >= 4 && r <= 6)) break;
                if (!depth) rank = std::min(rank,r);
            }
            operand = !operand;
        }
        if (i >= end || operand || depth || n < 64 || n > ARM_TREE_LIMIT ||
            i-k < def.tokens()/2 || left >= rank) continue;
        auto stop = kind[i];
        auto right = ArmEmitter<ArmFlowCode>::precedence(stop);
        if (stop != TK_RPAREN && stop != TK_SEMI && stop != TK_COMMA && stop != TK_RBRACE &&
            stop != TK_LAND && stop != TK_LOR && stop != TK_QUEST && stop != TK_COLON &&
            !(right >= 4 && right <= 6 && right < rank)) continue;
        blocks.push_back({def.index,k+1,k+1,i,0,0});
        blocks.back().mode = ARM_TREE;
        blocks.back().leaves = n;
        return;
    }
    // A long return expression can itself be the dominant statement.
    // Split immediately before operators of the lowest left-associative
    // precedence. Parenthesized subexpressions stay intact. The shader
    // checks the actual accumulator type at every cut before committing.
    if (best.empty()) for (uint32_t k = def.body+1; k < limit; ++k) {
        if (kind[k] != TK_RETURN) continue;
        uint32_t rank = 9, at = k, i = k+1;
        for (; i < end && kind[i] != TK_SEMI; ++i) {
            auto op = kind[i];
            if (op == TK_LPAREN || op == TK_LBRACK) {
                auto past = ts.d_match[i];
                if (past <= i || past >= end) break;
                i = past;
                continue;
            }
            if (op == TK_LBRACE || op == TK_RBRACE || op == TK_LAND || op == TK_LOR ||
                op == TK_QUEST || op == TK_COLON || op == TK_COMMA ||
                (op >= TK_ASSIGN && op <= TK_OR_ASSIGN)) break;
            uint32_t r = ArmEmitter<ArmFlowCode>::precedence(op);
            if (!r || r > rank || r == 9) continue;
            if (r < rank) {
                cuts.clear();
                rank = r;
                at = k;
            }
            if (i-at >= budget) {
                cuts.push_back({at,i});
                at = i;
            }
        }
        if (i < end && kind[i] == TK_SEMI && at > k) {
            cuts.push_back({at,i+1});
            finish();
            if (!best.empty()) { mode = ARM_EXPRESSION; break; }
        }
        cuts.clear();
        k = i;
    }
    uint32_t call = 0, binding = 0;
    for (auto part : best) {
        while (call < def.calls && call_tokens[first_call+call] < part.begin) ++call;
        while (binding < def.bindings && refs[def.refs+binding].token < part.begin) ++binding;
        blocks.push_back({def.index,best.front().begin,part.begin,part.end,call,binding});
        blocks.back().mode = mode;
    }
}

// Schedule long functions alongside ordinary jobs. Shorter bodies run
// directly in the worker pass, leaving only the owners for the merge.
// Scratch exhaustion must leave a prefix, never a hole in an expression.
void ArmBatch::schedule_blocks(const std::vector<ArmUnit>& units) {
    blocks.clear();
    ir_ops = ir_literals = scratch_bytes = confirmed = indexed = 0;
    list_blocks = expression_blocks = scattered_blocks = 0;
    type_tiles.clear();
    type_candidates = 0;
    for (uint32_t i = 0; i < gpu_flow; ++i) {
        auto range = flow[i].range;
        if (!arm_parallel_types(range)) continue;
        for (uint32_t j = 0; j < range.end-range.first; j += 256)
            type_tiles.push_back({i,range.first+j,0});
    }
    trees.clear();
    tree_blocks = tree_operators = 0;
    pack_statements = false;
    block_words = block_sites = parallel_blocks = parallel_tokens = 0;
    if (!gpu_flow) return;
    for (const auto& unit : units) for (auto part : unit.blocks) {
        auto& job = flow[part.owner];
        // A failed speculative parse leaves the block for its owner.
        // Bound scratch to 64 MiB of words and 32 MiB of relocations.
        uint32_t tokens = std::max(part.anchor-job.range.first,part.end-part.first);
        uint32_t capacity = 64+tokens*6;
        if (part.mode == ARM_TREE)
            capacity = std::max(capacity, 1+ARM_TREE_LOCALS+ARM_TREE_WORDS*part.leaves);
        uint32_t sites = std::min(8+tokens,job.targets+job.bindings+job.extra_sites);
        part.site_capacity = sites;
        if (block_words+capacity > (1u<<24) || block_sites+sites > (1u<<22)) return;
        part.word = word_count+block_words-job.first_word;
        part.site = site_count+block_sites-job.first_target-job.first_ref;
        part.capacity = capacity;
        block_words += capacity;
        block_sites += sites;
        if (!job.blocks) job.first_block = blocks.size();
        ++job.blocks;
        if (part.mode == ARM_TREE) trees.push_back(blocks.size());
        if (part.mode && job.blocks >= 32) pack_statements = true;
        blocks.push_back(part);
    }
}

void ArmUnit::stage(const TokenStreamSoA& ts, ArmBatch& batch) {
    size_t simple = first, wide = flow_first, host = batch.gpu_flow+host_first;
    ArmPlan cursor = base;
    for (auto record : records) {
        record.first_field += uint32_t(base.fields);
        batch.records[cursor.records++] = record;
    }
    std::copy(fields.begin(),fields.end(),batch.fields.ptr+base.fields);
    // Keep declaration order for initializers. Reverse insertion makes
    // a bucket traverse fields in the same order as the linear lookup.
    if (batch.gpu_flow) for (const auto& rec : records) {
        if (rec.count < ARM_INDEXED_FIELDS) continue;
        auto* members = batch.fields.ptr+base.fields+rec.first_field;
        for (uint32_t i = rec.count; i; --i) {
            auto& f = members[i-1];
            auto& head = members[uint32_t(ts.d_val[f.name]) % rec.count].head;
            f.next = head;
            head = uint16_t(i);
        }
    }
    for (auto& type : callbacks) batch.signatures[cursor.targets++] = type;
    // A large function in another translation unit should not hide the
    // longest candidate in this one. Avoid splitting tiny units just
    // because they share a request with a very large definition.
    uint32_t split_min = std::min(batch.split_min,std::max(1024u,longest_gpu));
    uint32_t next_call = 0;
    for (auto& def : definitions) {
        uint32_t first_call = next_call;
        next_call += def.calls;
        if (!def.flow) {
            def.index = simple++;
            batch.leaves[def.index] = def.range;
            continue;
        }
        def.index = def.tokens() <= batch.gpu_limit ? wide++ : host++;
        auto& job = batch.flow[def.index];
        job = {def.range, def.calls, def.bindings, uint32_t(cursor.targets),
               uint32_t(cursor.bindings), uint32_t(cursor.words), def.capacity(),
               uint32_t(base.targets), uint32_t(callbacks.size()), uint32_t(base.records), uint32_t(records.size()), plain_char, def.extra_sites()};
        job.linux_abi = linux_abi;
        if (def.index < batch.gpu_flow)
            job.scratch = ArmScratch::plan(ts.d_kind,def.range,def.extended_math);
        if (def.index < batch.gpu_flow && def.tokens() >= split_min) {
            auto prior = blocks.size();
            if (def.tokens() >= 8192) find_blocks(ts,def,first_call);
            if (blocks.size() == prior) find_statements(ts,def,first_call,batch.syntax);
        }
        cursor.append({def.calls, def.bindings+def.extra_sites(), def.capacity()});
        for (uint32_t i = 0; i < def.bindings; ++i) {
            auto ref = refs[def.refs+i];
            if (ref.index != ARM_ALIAS && ref.index != ARM_ENUM && ref.index != ARM_CASE &&
                ref.index != ARM_LABEL && ref.index != ARM_EVAL &&
                ts.d_kind[ref.token] != TK_FLOAT && ts.d_kind[ref.token] != PENDING_LITERAL) {
                bool ext = ref.index & ARM_FUNCTION ? resolve(ts, ref.token).symbol == UINT32_MAX
                                                    : globals[ref.index].section == MachImage::undefined;
                if (!(ref.index & ARM_FUNCTION) && globals[ref.index].attrs.tls) ref.type |= ARM_TLS;
                if (ext) ref.index |= ARM_IMPORT;
            }
            batch.refs[job.first_ref+i] = ref;
        }
        for (uint32_t n = 0; n < def.calls; ++n) {
            uint32_t k = call_tokens.at(first_call+n);
            auto& dest = batch.signatures[job.first_target+n];
            auto key = callee(ts,k);
            if (auto builtin = special_builtin(key)) {
                dest = {};
                dest.result = builtin;
                if (builtin == ARM_LOG_FORMAT || builtin == ARM_LOG_SIZE) log_format(ts,k,dest);
            } else if (!callbacks.empty() && !symbols.count(key)) {
                // Only a typed local or global callback can satisfy this
                // call. The GPU resolves the nearest lexical binding.
                dest = {};
                dest.result = ARM_INVALID;
            } else {
                const auto& signature = resolve(ts,k);
                dest = signature.type;
                if (signature.neon) {
                    if (dest.variadic || !dest.arity || dest.arity > ARM_NEON_RESULT)
                        throw runtime_error("invalid ARM64 NEON signature");
                    dest.args[ARM_NEON_RESULT] = dest.result;
                    dest.result = signature.neon;
                }
            }
        }

    }
}

// Darwin runs module initializers in table order. Register destructors
// after constructors of equal priority, so __cxa_atexit runs the
// destructors in reverse priority and source order, including at dlclose.
struct ArmInitializers {
    struct Entry { uint32_t priority, symbol; bool destructor; };
    std::vector<Entry> entries;
    std::vector<std::string> names;
    uint32_t section = 0, start = 0;

    void add(ArmLifetime hook, uint32_t symbol) {
        if (hook.init != UINT32_MAX) entries.push_back({hook.init,symbol,false});
        if (hook.fini != UINT32_MAX) entries.push_back({hook.fini,symbol,true});
    }

    // x0 = destructor, x1 = NULL, x2 = &__dso_handle. Tail-branch to
    // __cxa_atexit so the runtime returns directly to the loader.
    static constexpr uint32_t thunk[] = {
        0x90000000u, 0x91000000u, 0xaa1f03e1u,
        0x90000002u, 0x91000042u, 0x14000000u
    };
    void prepare(MachImage& image) {
        if (entries.empty()) return;
        std::stable_sort(entries.begin(),entries.end(),[](Entry a, Entry b) {
            return a.priority == b.priority ? a.destructor < b.destructor : a.priority < b.priority;
        });
        auto imported = [&](std::string_view name) {
            for (uint32_t i = 0; i < image.symbols.size(); ++i)
                if (image.symbols[i].name == name) return i;
            return image.add(name);
        };
        uint32_t handle = 0, registration = 0;
        for (auto e : entries) {
            if (e.destructor) {
                if (names.empty()) {
                    section = image.custom("__TEXT,__StaticInit",true,MachImage::text);
                    handle = imported("__dso_handle");
                    registration = imported("__cxa_atexit");
                    names.reserve(entries.size());
                }
                auto at = image.allocate(section,sizeof(thunk),4);
                if (names.empty()) start = at;
                auto& refs = image.sections[section].fixups;
                refs.push_back({at,MachImage::page,e.symbol});
                refs.push_back({at+4,MachImage::pageoff,e.symbol});
                refs.push_back({at+12,MachImage::page,handle});
                refs.push_back({at+16,MachImage::pageoff,handle});
                refs.push_back({at+20,MachImage::branch,registration});
                names.push_back(".register."+std::to_string(e.symbol));
                e.symbol = image.add(names.back(),section,at,true);
            }
            auto slot = image.allocate(MachImage::module_init,8,8);
            image.sections[MachImage::module_init].fixups.push_back({slot,MachImage::address,e.symbol});
        }
    }
};

Bytes ArmUnit::object(const TokenStreamSoA& ts, const TuDesc& td, const ArmBatch& batch,
                      MachPacket* packet, bool check) {
    MachImage image;
    if (linux_abi) {
        image.linux_abi = true;
        image.sections[MachImage::text].section = ".text";
        image.sections[MachImage::constants].section = ".rodata";
        image.sections[MachImage::data].section = ".data";
        image.sections[MachImage::bss].section = ".bss";
    }
    ArmInitializers initializers;
    const ArmAttributes defaults{};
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
        auto* wide = def.flow ? &batch.code(def.index) : nullptr;
        uint32_t id = wide ? wide->name : f->name;
        check_token(id);
        if ((f && (!f->count || f->count > ArmCode::capacity)) ||
            (wide && (!wide->count || wide->calls > def.calls+def.bindings+def.extra_sites() || wide->count > def.capacity())))
            throw runtime_error("unsupported ARM64 statement or expression at byte " +
                                std::to_string(ts.d_off[id] - td.pp_off));
        auto name = spelling(ts, id);
        if (symbols.empty() && !names.insert(name).second)
            throw runtime_error("duplicate definition of " + std::string(name));
        const auto& attrs = def.attributes ? attributes[def.attributes-1] : defaults;
        auto section = image.custom(attrs.section,true,MachImage::text);
        auto size = (wide ? wide->count : f->count)*4;
        uint32_t at = image.allocate(section,size,std::max(4u,attrs.align));
        auto id_function = image.add(name,section,at,def.local,attrs.descriptor,attrs.hidden);
        if (linux_abi && attrs.lifetime.active()) throw runtime_error("unsupported kernel constructor");
        image.symbols.back().size = size;
        if (attrs.lifetime.active()) initializers.add(attrs.lifetime,id_function);
    }
    for (const auto& a : alias_symbols) {
        auto target = image.symbols.at(symbols.at(a.target).symbol);
        image.add(a.name,target.section,target.offset,false,a.descriptor,a.hidden);
        image.symbols.back().size = target.size;
    }
    // Public and private names designate TLV descriptors. Initial bytes
    // and their relocations instead belong to the per-thread template.
    uint32_t bootstrap = UINT32_MAX;
    std::vector<std::string> templates;
    for (auto& g : globals) {
        if (linux_abi && g.attrs.tls) throw runtime_error("unsupported kernel TLS");
        if (g.section == MachImage::undefined) continue;
        bool record = arm_record(g.type);
        uint32_t stride = record ? records[g.type-ARM_RECORD].size : arm_size(g.type);
        uint32_t align = record ? records[g.type-ARM_RECORD].align : stride;
        if (g.attrs.tls) g.section = g.initialized ? MachImage::thread_data : MachImage::thread_bss;
        else g.section = image.custom(g.attrs.section,false,g.section);
        g.offset = image.allocate(g.section, MachImage::checked(uint64_t(stride)*(g.count ? g.count : 1)),
                                  std::max(align,g.attrs.align));
        if (g.attrs.tls) {
            if (bootstrap == UINT32_MAX) {
                bootstrap = image.add("_tlv_bootstrap");
                templates.reserve(globals.size());
            }
            templates.push_back(g.name+"$tlv$init");
            auto init = image.add(templates.back(),g.section,g.offset,true);
            auto at = image.allocate(MachImage::thread_vars,24,8);
            g.symbol = image.add(g.name,MachImage::thread_vars,at,g.local,g.attrs.descriptor,g.attrs.hidden);
            auto& table = image.sections[MachImage::thread_vars].fixups;
            table.push_back({at,MachImage::address,bootstrap});
            table.push_back({at+16,MachImage::address,init});
        } else g.symbol = image.add(g.name, g.section, g.offset, g.local, g.attrs.descriptor,g.attrs.hidden);
        image.symbols.back().size = image.sections[g.section].size - g.offset;
    }
    auto object_symbol = [&](Global& g) {
        if (g.symbol == UINT32_MAX) g.symbol = image.add(g.name);
        return g.symbol;
    };
    auto address_symbol = [&](uint32_t target) {
        if (!(target & ARM_FUNCTION)) return object_symbol(globals.at(target));
        uint32_t token = target & ~ARM_FUNCTION;
        check_token(token);
        auto& sig = resolve(ts, token);
        if (sig.symbol == UINT32_MAX) {
            if (sig.local) throw runtime_error("undefined ARM64 static callback");
            sig.symbol = image.add(callee(ts, token));
        }
        return sig.symbol;
    };
    struct LabelSite { uint32_t function; uint64_t offset; };
    std::unordered_map<uint32_t, LabelSite> labels;
    auto branch = [&](MachImage::Section& text, uint32_t offset, uint32_t token, uint32_t arity) {
        check_token(token);
        auto& sig = resolve(ts, token);
        if (arity != UINT32_MAX && sig.type.arity != arity)
            throw runtime_error("wrong number of arguments for " + std::string(spelling(ts, token)));
        if (sig.symbol == UINT32_MAX) {
            if (sig.local) throw runtime_error("undefined static ARM64 function");
            sig.symbol = image.add(callee(ts, token));
        }
        text.fixups.push_back({offset, MachImage::branch, sig.symbol});
    };
    constexpr std::string_view helpers[] = {
        "__floattisf","__floattidf","__floatuntisf","__floatuntidf",
        "__fixsfti","__fixdfti","__fixunssfti","__fixunsdfti",
        "__mulsc3","__muldc3","__divsc3","__divdc3","__atomic_is_lock_free"
    };
    uint32_t runtime[std::size(helpers)] = {};
    for (const auto& def : definitions) {
        auto symbol = image.symbols[&def-definitions.data()];
        auto& text = image.sections[symbol.section];
        uint32_t offset = symbol.offset;
        if (!def.flow) {
            auto& f = batch.compact[def.index];
            if (f.callee) branch(text,offset+f.count*4-4, f.callee, f.arity);
            continue;
        }
        auto& f = batch.code(def.index);
        auto* sites = batch.calls(def.index);
        auto* words = batch.instructions(def.index);
        for (uint32_t j = 0; j < f.calls; ++j) {
            auto site = sites[j];
            if (site.word & ARM_LABEL_SITE) {
                uint32_t at = site.word & ~ARM_LABEL_SITE;
                if (at >= f.count || site.token <= def.body || site.token >= def.range.end)
                    throw runtime_error("invalid ARM64 label address");
                uint32_t function = uint32_t(&def-definitions.data());
                labels.emplace(site.token,LabelSite{function,4ull*at});
                continue;
            }
            if (site.word & ARM_RUNTIME_SITE) {
                uint32_t at = site.word & ~ARM_RUNTIME_SITE;
                if (site.token >= std::size(helpers) || at >= f.count || words[at] != 0x94000000u)
                    throw runtime_error("invalid ARM64 arithmetic helper");
                auto& index = runtime[site.token];
                if (!index) index = 1+image.add(helpers[site.token]);
                text.fixups.push_back({offset+4*at,MachImage::branch,index-1});
                continue;
            }
            uint32_t word = site.word & ~ARM_DATA_SITE;
            if (site.word & ARM_DATA_SITE) {
                uint32_t symbol = address_symbol(site.token);
                bool ext = image.symbols.at(symbol).section == MachImage::undefined;
                bool tls = !(site.token & ARM_FUNCTION) && globals.at(site.token).attrs.tls;
                if (word+1 >= f.count || (words[word] & ~31u) != 0x90000000u ||
                    (words[word+1] & ~1023u) != (ext || tls ? 0xf9400000u : 0x91000000u))
                    throw runtime_error("invalid ARM64 data relocation");
                text.fixups.push_back({offset+word*4, tls ? MachImage::tlvp : ext ? MachImage::got : MachImage::page, symbol});
                text.fixups.push_back({offset+word*4+4, tls ? MachImage::tlvpoff : ext ? MachImage::gotoff : MachImage::pageoff, symbol});
            } else {
                if (word >= f.count || words[word] != 0x94000000u)
                    throw runtime_error("invalid ARM64 call relocation");
                branch(text,offset+word*4, site.token, UINT32_MAX);
            }
        }
    }
    // A label pointer is an unsigned Mach-O relocation against the
    // function symbol, with the byte offset stored in the data slot.
    for (auto& g : globals) {
        for (auto addr : g.addresses) {
            uint32_t symbol;
            if (addr.target & ARM_LABEL_VALUE) {
                auto found = labels.find(addr.target & ~ARM_LABEL_VALUE);
                if (found == labels.end() || size_t(addr.offset)+8 > g.bytes.size())
                    throw runtime_error("unresolved ARM64 label address");
                symbol = found->second.function;
                memcpy(g.bytes.data()+addr.offset,&found->second.offset,8);
            } else symbol = address_symbol(addr.target);
            image.sections[g.section].fixups.push_back({g.offset+addr.offset, MachImage::address, symbol});
        }
    }
    if (linux_abi) {
        std::vector<Bytes> payloads(image.sections.size());
        for (size_t i = 0; i < payloads.size(); ++i)
            if (i != MachImage::bss) payloads[i].resize(image.sections[i].size);
        auto fill = [&](uint32_t id, const void* bytes, size_t length) {
            auto& sym = image.symbols.at(id);
            auto& section = payloads.at(sym.section);
            if (length > sym.size || sym.offset+length > section.size())
                throw runtime_error("invalid AArch64 ELF payload");
            memcpy(section.data()+sym.offset,bytes,length);
        };
        for (size_t i = 0; i < definitions.size(); ++i) {
            auto& def = definitions[i];
            auto code = def.flow ? batch.instructions(def.index) : batch.compact[def.index].words;
            fill(i,code,image.symbols[i].size);
        }
        for (const auto& g : globals)
            if (!g.bytes.empty()) fill(g.symbol,g.bytes.data(),g.bytes.size());
        return image.elf(payloads,assembly);
    }
    initializers.prepare(image);
    Bytes extra;
    if (!assembly.empty()) extra = assemble_text(assembly,"arm64-apple-macos11");
    // File-scope assembly can branch across labels, so preserve adjacency
    // even if the linker performs dead stripping.
    std::vector<MachImage::Fragment> fragments;
    if (!extra.empty()) fragments = image.merge_assembly(extra);
    auto layout = image.plan();
    if (packet) image.stage(layout,extra.empty(),*packet);
    bool scalar = !packet || check;
    Bytes out;
    if (scalar) out = image.layout(layout,extra.empty());
    auto literal = [&](uint32_t section, uint32_t offset, const void* bytes, size_t length) {
        uint32_t pos = image.content+image.sections[section].addr+offset;
        if (packet) packet->literal(pos,bytes,length);
        if (scalar) memcpy(out.data()+pos,bytes,length);
    };
    for (auto& f : fragments)
        if (f.section != MachImage::bss && f.size)
            literal(f.section,f.start,extra.data()+f.data,f.size);
    for (size_t i = 0; i < initializers.names.size(); ++i)
        literal(initializers.section,initializers.start+i*sizeof(initializers.thunk),
                initializers.thunk,sizeof(initializers.thunk));
    for (const auto& def : definitions) {
        auto sym = image.symbols[&def-definitions.data()];
        uint32_t pos = image.content+image.sections[sym.section].addr+sym.offset;
        auto index = def.index;
        auto* code = def.flow ? batch.instructions(index) : batch.compact[index].words;
        size_t size = 4ull*(def.flow ? batch.code(index).count : batch.compact[index].count);
        if (packet) {
            if (!def.flow)
                packet->copy(pos,size,MachCopy::leaf,index*sizeof(ArmCode)+offsetof(ArmCode,words));
            else if (index < batch.gpu_flow)
                packet->copy(pos,size,MachCopy::flow,size_t(batch.flow[index].first_word)*4);
            else packet->literal(pos,code,size); // hybrid host function
        }
        if (scalar) memcpy(out.data()+pos,code,size);
    }
    for (const auto& g : globals)
        if (!g.bytes.empty()) literal(g.section,g.offset,g.bytes.data(),g.bytes.size());
    return out;
}
} // namespace gpucc
