#pragma once

// Included by arm64.hpp. Keep the large per-function buffers off the
// compact path. The host resolves direct call signatures in token order.
// Results list instruction fixups in emission order. A data site covers a
// pair of instructions, with an import going through the global offset table.
enum : uint32_t { ARM_DATA_SITE = 0x80000000u, ARM_LABEL_SITE = 0x40000000u, ARM_RUNTIME_SITE = 0x20000000u, ARM_TLS = 0x20000000u, ARM_IMPORT = 0x80000000u };
struct ArmFlowJob {
    ArmJob range;
    uint32_t targets, bindings;
    uint32_t first_target, first_ref, first_word, capacity;
    uint32_t first_callback, callbacks;
    uint32_t first_record, records, plain_char, extra_sites;
    uint32_t first_block = 0, blocks = 0, scratch = 0, linux_abi = 0;
};
inline uint32_t arm_memory_word(bool write, uint32_t t, uint32_t reg, uint32_t addr, uint32_t offset) {
    uint32_t size = arm_size(t);
#ifdef GPUCC_METAL_SHADER
    return arm_access(write,size,!(t&1),reg,addr,offset/size);
#else
    uint32_t insn = size == 8 ? 0xf9000000u : size == 4 ? 0xb9000000u :
            size == 2 ? 0x79000000u : 0x39000000u;
    if (!write) insn |= (size < 4 && !(t & 1)) ? 0x00c00000u : 0x00400000u;
    return insn | ((offset/size) << 10) | (addr << 5) | reg;
#endif
}

inline bool arm_tree_leaf(uint8_t k) {
    return k == TK_IDENT || k == TK_INT || k == TK_CHAR || k == TK_FLOAT || k == PENDING_LITERAL;
}
#include "arm64_syntax.hpp"
// Skip the extra dispatch for short definitions with few repeated
// queries. All scheduled trees cross the same 256-token threshold.
inline bool arm_parallel_types(ArmJob range) { return range.end-range.first > 256; }
struct ArmTypeTile { uint32_t owner, first, count; };
struct ArmCall { uint32_t word, token; };
struct ArmFlowCode {
    enum : uint32_t { typed = 1 };
    uint32_t name, count, calls, indexed, confirmed;
};

enum : uint32_t { ARM_BRACED, ARM_LIST, ARM_EXPRESSION, ARM_TREE };
// One group owns the full tree. Reserve 512 words for the live local
// names and types, then one node and two output slots per operand.
enum : uint32_t { ARM_TREE_LIMIT = 4096, ARM_TREE_LOCALS = 512, ARM_TREE_WORDS = 34 };
// Each lane parses a block, statement list or expression fragment. Its owner
// still parses the labels, verifies the entire source and owns every
// cross-block branch. The output is private until the next dispatch.
struct ArmBlock {
    uint32_t owner, anchor, first, end, target, binding;
    uint32_t word, site, capacity;
    ArmFlowCode output;
    uint32_t frame, alignment, flags, events, consumed, locals;
    uint32_t mode = ARM_BRACED, site_capacity = 0, leaves = 0;
    uint32_t offset = 0, span = 0, destination = 0, entries = 0;
};

// Each SIMD lane has exclusive use of a slice of a shared device arena.
// A fresh wave can reuse all slices. Small definitions cannot exhaust the
// language limits, so size those slices by token count, with room for
// temporary objects and the enclosing scope of a speculative interval.
enum : uint32_t { ARM_WAVE = 65536 };
struct ArmScratch {
    uint32_t names, arguments, levels, labels, cases;
    explicit ArmScratch(uint32_t packed) {
        names = 16*((packed>>28)+1);
        arguments = ((packed>>21)&127)+1;
        levels = (packed>>15)&63;
        labels = ((packed>>8)&127)+1;
        cases = 2*((packed&255)+1);
    }
#ifndef GPUCC_METAL_SHADER
    static uint32_t plan(const uint8_t* kind, ArmJob range, bool extended) {
        // Count possible pushes rather than reserving a full parser per
        // function. Keep room for implicit scopes, temporary aggregate
        // objects, matrix bounds and callbacks. Integer-pair and complex
        // arithmetic can allocate anonymous temporaries at every operator.
        uint32_t names = 8, arguments = 1, levels = 2, labels = 1, cases = 1;
        if (extended) names += 2*(range.end-range.first);
        for (uint32_t i = range.first; i < range.end; ++i) {
            auto k = kind[i];
            names += k == TK_IDENT || k == TK_LBRACE || k == TK_LPAREN || k == TK_LBRACK;
            arguments += k == TK_COMMA || k == TK_LPAREN;
            levels += k == TK_LBRACE || k == TK_IF || k == TK_ELSE || k == TK_DO ||
                      k == TK_WHILE || k == TK_FOR || k == TK_SWITCH;
            labels += k == TK_COLON;
            cases += k == TK_CASE;
        }
        return ((std::min(names,256u)-1)/16<<28) | ((std::min(arguments,128u)-1)<<21) |
               (std::min(levels,48u)<<15) | ((std::min(labels,128u)-1)<<8) | (std::min(cases,256u)-1);
    }
#endif
    // Word offsets, with the 64-bit case array first and an aligned end.
    uint32_t words() const {
        return (16 + 2*cases + 5*names + 2*arguments + 12*levels + 4*labels + 1) & ~1u;
    }
};

#ifdef GPUCC_METAL_SHADER
template<bool arm_parallel>
#endif
struct ArmFlowParser {
    ArmEmitter<ArmFlowCode> p;
    ARM_DEVICE const ArmFlowJob* job;
    ARM_DEVICE const ArmPrototype* signatures;
    ARM_DEVICE const ArmBinding* refs;
    ARM_DEVICE ArmCall* sites;
    ARM_DEVICE const ArmRecord* records;
    ARM_DEVICE const ArmField* fields;
    enum : uint32_t {
        slots = 256, frame_limit = 1u<<20, no_site = 0xffffffffu,
        static_storage = 0x40000u, dynamic_array = 0x80000u,
        matrix_parameter = 0x100000u, saved_bound = 0x200000u
    };
    struct Local { uint32_t name, type, offset, count, alignment; };
    struct Argument { uint32_t end, type; };
    uint32_t live, high, frame_align, target, staged, binding, join;
    uint32_t vector_end, site_capacity;
    // Call and short-circuit operators use the corresponding slot in
    // p.ops. No recursion is needed for nested calls or parentheses.
    struct Mark { uint32_t site, base, signature, first; };
    Mark marks[ARM_OPERATORS];
    struct Control {
        uint32_t kind, scope, start, exit, breaks, continues;
        bool entry;
        uint32_t first_case;
        uint32_t known, fixups, entries, first_range;
    };
    enum : uint32_t { control_limit = 48 };
    uint32_t level, entries;
    struct Label { uint32_t name, addr, chain, region; };
    uint32_t statement_regions[ARM_OPERATORS];
#ifdef GPUCC_METAL_SHADER
    device const ArmSyntax* syntax = nullptr;
    device ushort* recent;
    device Local* locals;
    device Argument* pending;
    device Control* stack;
    device Label* labels;
    device ulong* cases;
    uint name_limit, argument_limit, level_limit, label_limit, case_limit;

    void attach(device uint* arena) {
        static_assert(sizeof(Local)==20 && sizeof(Argument)==8 && sizeof(Control)==48 && sizeof(Label)==16);
        ArmScratch space(job->scratch);
        name_limit = space.names;
        argument_limit = space.arguments;
        level_limit = space.levels;
        label_limit = space.labels;
        case_limit = space.cases;
        recent = reinterpret_cast<device ushort*>(arena);
        if (syntax) {
            for (uint k = 0; k < 16; ++k) arena[k] = 0;
        }
        cases = reinterpret_cast<device ulong*>(arena+16);
        locals = reinterpret_cast<device Local*>(cases+case_limit);
        pending = reinterpret_cast<device Argument*>(locals+name_limit);
        stack = reinterpret_cast<device Control*>(pending+argument_limit);
        labels = reinterpret_cast<device Label*>(stack+level_limit);
    }
#else
    enum : uint32_t { name_limit = slots, argument_limit = 128, level_limit = control_limit,
                      label_limit = ARM_LABELS, case_limit = ARM_CASES };
    Local locals[slots];
    Argument pending[128];
    Control stack[control_limit];
    Label labels[ARM_LABELS];
    uint64_t cases[ARM_CASES];
#endif
    uint32_t nlabels, ncases, ranges;
    bool falls, has_vla, has_label_values, indirect_jump;
#ifdef GPUCC_METAL_SHADER
    device const uint* gaps;
    device const ulong* hashes;
    device ArmBlock* block_job = nullptr;
    device ArmBlock* next_block = nullptr;
    device ArmBlock* tree_job = nullptr;
    uint32_t tree_start = no_site;
    bool tree_worker = false;
    uint32_t remaining = 0;
    bool recording = false;
#endif

    ArmFlowParser(ARM_DEVICE const char* src, ARM_DEVICE const uint8_t* kind,
                  ARM_DEVICE const uint32_t* off, ARM_DEVICE const uint32_t* len,
                  ARM_DEVICE const ArmFlowJob* input, ARM_DEVICE ArmFlowCode* output,
                  ARM_DEVICE const ArmPrototype* types, ARM_DEVICE const ArmBinding* bindings,
                  ARM_DEVICE ArmCall* fixups, ARM_DEVICE uint32_t* code,
                  ARM_DEVICE const ArmRecord* layouts, ARM_DEVICE const ArmField* members)
        : p(src, kind, off, len, output), job(input), signatures(types),
          refs(bindings+input->first_ref), sites(fixups+input->first_target+input->first_ref) {
        records = layouts+job->first_record;
        p.layouts = records;
        p.fields = fields = members;
        p.plain_char = job->plain_char;
        p.bindings = refs;
        p.binding_count = input->bindings;
        p.words = code+input->first_word;
        p.capacity = input->capacity;
        site_capacity = input->targets+input->bindings+input->extra_sites;
    }

    // The index is only a hint. Check that the most recently installed
    // slot in this bucket is still live and holds the selected token.
    // A popped shadow, a collision or an inferred declaration can miss.
    void remember(uint32_t id) {
#ifdef GPUCC_METAL_SHADER
        if (syntax && id != no_site) recent[hashes[id]&31] = ushort(live);
#endif
    }
    uint32_t lookup(uint32_t id) const {
#ifdef GPUCC_METAL_SHADER
        if (syntax) {
            uint slot = recent[hashes[id]&31];
            if (!slot) return live;
            if (slot <= live) {
                uint key = locals[slot-1].name;
                if (key != no_site) {
                    if (p.kind[id] == TK_IDENT && syntax[id].link == key+1) {
                        ++p.out->confirmed;
                        return slot-1;
                    }
                    if (p.same(id,key)) {
                        ++p.out->indexed;
                        return slot-1;
                    }
                }
            }
        }
#endif
        for (uint32_t i = live; i; --i) {
            uint32_t key = locals[i-1].name;
            if (key == no_site) continue;
#ifdef GPUCC_METAL_SHADER
            if (live > 4 && hashes[key] != hashes[id]) continue;
#endif
            if (p.same(id,key)) return i-1;
        }
        return live;
    }

    bool variable_row(uint32_t t) const {
        return arm_record(t) && records[t-ARM_RECORD].numeric == ARM_VARIABLE_ROW;
    }
    bool variable_alias(uint32_t t) const {
        return arm_record(t) && records[t-ARM_RECORD].numeric == ARM_VARIABLE_TYPEDEF;
    }
    bool load_bound(uint32_t t, uint32_t reg) {
        for (uint32_t i = live; i; --i)
            if (locals[i-1].type == (saved_bound | t))
                return memory(false,ARM_LONG,reg,19,locals[i-1].offset);
        return false;
    }
    // Darwin requires 16-byte SP alignment at calls. All local bases are
    // 8-byte aligned. Elements within an array retain their natural stride.
    uint32_t extent() const {
        if (!live) return by_address(p.proto.result) ? 8u : 0u;
        auto v = locals[live-1];
        if (v.type == static_storage) return v.offset;
        if (v.type & matrix_parameter) return v.offset+8;
        if (v.type & dynamic_array) return v.offset+(variable_row(v.type & ARM_TYPE_MASK) ? 32 : 24);
        if (arm_record(v.type)) return v.offset + ((size_of(v.type)*(v.count ? v.count : 1)+7) & ~7u);
        return v.offset + (v.count ? (arm_size(v.type)*v.count+7) & ~7u : 8u);
    }
    // An argument may itself be a call or compound literal. Preserve all
    // previous argument copies when a new aggregate temporary is bound.
    uint32_t temporary_base() const {
        uint32_t bytes = extent();
        if (vector_end > bytes) bytes = vector_end;
        return staged && pending[staged-1].end > bytes ? pending[staged-1].end : bytes;
    }
    bool bind(uint32_t name, uint32_t type, uint32_t count, uint32_t alignment = 0) {
        if (type == ARM_INVALID || type == ARM_VOID || live == name_limit || count > frame_limit) return false;
        if (arm_record(type) && (type-ARM_RECORD >= job->records || !size_of(type) || uint64_t(size_of(type))*(count ? count : 1u) > frame_limit)) return false;
        uint32_t start = temporary_base();
        if (!alignment && arm_record(type)) alignment = align_of(type);
        if (alignment) {
            if (alignment > frame_limit || alignment < align_of(type)) return false;
            if (alignment > frame_align) frame_align = alignment;
            start = (start+alignment-1) & ~(alignment-1);
        }
        locals[live++] = Local{name, type, start, count, alignment};
        remember(name);
        uint32_t bytes = extent();
        if (bytes > frame_limit) return false;
        if (bytes > high) high = bytes;
        return true;
    }
    bool memory(bool write, uint32_t t, uint32_t reg, uint32_t addr, uint32_t offset = 0) {
        uint32_t size = arm_size(t);
        if (!size || offset % size) return false;
        if (offset/size >= 4096) {
            if (addr != 19 || reg == 17 || !frame_address(17,offset)) return false;
            addr = 17;
            offset = 0;
        }
        return p.emit(arm_memory_word(write,t,reg,addr,offset));
    }
    bool value(uint32_t slot, uint32_t id) {
        if (p.depth == 8 || slot >= live) return false;
        auto v = locals[slot];
        if (v.type == static_storage) return global_value(id);
        uint32_t r = 8+p.depth;
        if (v.type & matrix_parameter) {
            p.values[p.depth++] = {r,v.type & ARM_TYPE_MASK,ARM_SAVED_STRIDE | v.count};
            return memory(false,ARM_LONG,r,19,v.offset);
        }
        if (v.type & dynamic_array) {
            // The combination of an lvalue marker and an array bound
            // denotes a VLA descriptor. sizeof reads its saved byte count.
            p.values[p.depth++] = {r, (v.type & ARM_TYPE_MASK) | ARM_LVALUE | ARM_ARRAY, slot+1};
            return memory(false, ARM_LONG, r, 19, v.offset);
        }
        // Delay lvalue-to-rvalue conversion until the consumer is known.
        uint32_t t = v.type | (v.count ? ARM_ARRAY : ARM_LVALUE);
        p.values[p.depth++] = {r, t, v.count};
        return frame_address(r,v.offset);
    }
    bool global_address(ArmBinding ref, uint32_t r) {
        sites[p.out->calls++] = ArmCall{p.used | ARM_DATA_SITE, ref.index & ~ARM_IMPORT};
        if (ref.type & ARM_TLS) {
            // Darwin TLV resolvers preserve all expression registers.
            // Pass the descriptor in x0, call its thunk and keep the
            // thread-specific address returned in x0.
            return p.emit(0x90000000u) && p.emit(0xf9400000u) &&
                   p.emit(0xf9400010u) && p.emit(0xd63f0200u) && p.emit(0xaa0003e0u | r);
        }
        uint32_t base = ref.index & ARM_IMPORT ? 0xf9400000u : 0x91000000u;
        return p.emit(0x90000000u | r) && p.emit(base | (r << 5) | r);
    }
    bool global_value(uint32_t token) {
        // The parser consumes tokens monotonically, including sizeof and
        // the update clauses of for loops. Skip any shadowed names once.
        while (binding < job->bindings) {
            auto ref = refs[binding++];
            if (ref.token != token) continue;
            // The low word of a literal can equal any binding sentinel.
            if (p.kind[token] == TK_FLOAT || p.kind[token] == PENDING_LITERAL) {
                uint64_t bits = (uint64_t(ref.upper) << 32) | ref.index;
                if (arm_fp(ref.type)) return p.immediate(bits,ref.type);
                if (complex_type(ref.type)) return imaginary(bits,ref.type);
            }
            if (ref.index == ARM_ALIAS) return false;
            if (ref.index == ARM_ENUM) return p.immediate(ref.upper,ref.type);
            if (p.out->calls >= site_capacity || p.depth == 8) return false;
            uint32_t r = 8+p.depth;
            p.values[p.depth++] = {r, ref.type & ~ARM_TLS, ref.upper};
            return global_address(ref,r);
        }
        return false;
    }
    uint32_t value_type(uint32_t t) const {
        if ((t == ARM_ATOMIC_I128 || t == ARM_ATOMIC_U128) &&
            records[t-ARM_RECORD].numeric == ARM_INTEGER_PAIR)
            return t-(ARM_ATOMIC_I128-ARM_I128);
        return arm_unqualified(t);
    }
    bool atomic_object(uint32_t t) const { return value_type(t) != t; }
    bool read(uint32_t i) {
        auto v = p.values[i];
        uint32_t t = v.type & ARM_TYPE_MASK;
        if (v.type & ARM_ARRAY) {
            p.values[i].bits = 0;
            if (variable_row(t)) {
                if (!v.bits || v.bits > live) return false;
                p.values[i].bits = ARM_SAVED_STRIDE | (locals[v.bits-1].offset+24);
            }
            if (!arm_deeper(t)) return false;
            p.values[i].type = arm_pointer_to(t);
        } else if (v.type & ARM_LVALUE) {
            p.values[i].type = t;
            if (atomic_object(t)) return !v.bits && implicit_atomic(i,t,ARM_LOAD);
            if (arm_record(t)) return true;
            if (v.bits) {
                p.values[i].bits = 0;
                if ((v.bits >> 8) < 32) p.values[i].type = ARM_INT;
                return memory(false, t, v.reg, v.reg) && extract(t, v.reg, v.bits);
            }
            auto last = p.instruction(p.used-1);
            // Fold the immediately preceding add xN,x19,#local into ldr.
            if ((last & 0xffc003ffu) == (0x91000260u | v.reg)) {
                --p.used;
                return memory(false, t, v.reg, 19, (last >> 10) & 4095);
            }
            return memory(false, t, v.reg, v.reg);
        }
        return t != ARM_VOID;
    }
    bool dereference() {
        if (!p.depth || !read(p.depth-1)) return false;
        uint32_t t = p.values[p.depth-1].type;
        if (arm_record(t)) return false;
        if (arm_callback(t)) return true;
        if (t < ARM_PTR || t == ARM_VOID + ARM_PTR) return false;
        uint32_t base = arm_pointee(t);
        // A pointer to a row provides the stride for indexing and sizeof.
        // It does not describe the allocation behind the pointer, which
        // can span several rows. Keep the bound separate from provenance.
        if (variable_row(base)) {
            if (!(p.values[p.depth-1].bits & ARM_SAVED_STRIDE)) return false;
            auto f = fields[records[base-ARM_RECORD].first_field];
            p.values[p.depth-1].type = f.type | ARM_ARRAY | ARM_LVALUE;
            return true;
        }
        if (p.values[p.depth-1].bits) {
            p.values[p.depth-1].type = base | ARM_ARRAY | ARM_UNKNOWN_EXTENT;
            return true;
        }
        if (arm_record(base) && !records[base-ARM_RECORD].count) {
            auto f = fields[records[base-ARM_RECORD].first_field];
            if (!(f.bits & ARM_ARRAY_FIELD)) return false;
            p.values[p.depth-1].type = f.type | ARM_ARRAY | ARM_UNKNOWN_EXTENT;
            p.values[p.depth-1].bits = f.bits & ~ARM_ARRAY_FIELD;
        } else p.values[p.depth-1].type = base | ARM_LVALUE;
        return true;
    }
    // Apple packs fixed arguments that don't fit in registers at their
    // natural alignment. Unnamed arguments occupy consecutive 8-byte slots.
    struct Placement {
        uint32_t integer, floating, bytes;
        bool aapcs;
        // 0..7 selects a register in the corresponding bank. All other
        // locations are represented by the stack offset plus eight.
        uint32_t next(uint32_t t, bool unnamed = false) {
            if (aapcs) unnamed = false;
            if (!unnamed) {
                if (arm_fp(t)) {
                    if (floating < 8) return floating++;
                } else if (integer < 8) return integer++;
            }
            uint32_t width = aapcs || unnamed ? 8u : arm_size(t);
            uint32_t pos = (bytes+width-1) & ~(width-1);
            bytes = pos+width;
            return pos+8;
        }
    };
    #include "arm64_int128.hpp"
    #include "arm64_complex.hpp"
    #include "arm64_record.hpp"
    #include "arm64_asm.hpp"
    #include "arm64_builtin.hpp"
    #include "arm64_neon.hpp"

    bool stage_args(Mark mark) const {
        ARM_DEVICE const auto& type = signatures[mark.signature];
        if (job->extra_sites || type.variadic || mark.base + type.arity > 5) return true;
        for (uint32_t i = 0; i < type.arity; ++i)
            if (arm_record(type.args[i])) return true;
        return false;
    }
    uint32_t staged_size(uint32_t t) const {
        return arm_record(t) ? (size_of(t)+7) & ~7u : 8u;
    }
    // Save an argument as soon as its expression is complete. Nested calls
    // start above these slots and pop their own arguments independently.
    __attribute__((noinline)) bool argument(Mark mark) {
        if (p.depth <= mark.base || !read(p.depth-1)) return false;
        if (!stage_args(mark)) return true;
        if (p.depth != mark.base+1 || staged >= argument_limit) return false;
        auto type = signatures[mark.signature];
        uint32_t i = staged - mark.first;
        if (i >= type.arity && !type.variadic) return false;
        uint32_t t = i < type.arity ? type.args[i] : arm_default_argument(p.values[mark.base].type);
        if (arm_record(t) && records[t-ARM_RECORD].numeric == ARM_POINTER_UNION &&
            p.values[mark.base].type != t) {
            auto rec = records[t-ARM_RECORD];
            uint32_t actual = p.values[mark.base].type;
            bool member = actual == ARM_PTR+ARM_VOID;
            for (uint32_t n = 0; n < rec.count && !member; ++n)
                member = fields[rec.first_field+n].type == actual;
            if (!member) return false;
            t = actual;
        }
        if (!coerce(mark.base,t)) return false;
        uint32_t offset = temporary_base(), end = offset+staged_size(t);
        if (end <= offset || end > frame_limit) return false;
        pending[staged++] = Argument{end,t};
        if (end > high) high = end;
        --p.depth;
        if (arm_record(t)) return frame_address(17,offset) && copy_value(t,17,8+mark.base);
        return memory(true,ARM_LONG,8+mark.base,19,offset);
    }
    __attribute__((noinline)) bool call(Mark mark) {
        auto type = signatures[mark.signature];
        bool indirect_call = mark.site == no_site;
        if (type.result == ARM_INVALID || mark.base >= 8 || (indirect_call && !mark.base)) return false;
        uint32_t result = mark.base - uint32_t(indirect_call);
        if (p.depth > mark.base && !argument(mark)) return false;
        bool stack_call = stage_args(mark);
        uint32_t count = stack_call ? staged-mark.first : p.depth-mark.base;
        if (count < type.arity || (count > type.arity && !type.variadic)) return false;
        uint32_t destination = 0;
        if (arm_record(type.result)) {
            if (!bind(no_site,type.result,0)) return false;
            destination = locals[live-1].offset;
        }
        uint32_t spill = temporary_base();
        if (spill + result*8 > high) high = spill + result*8;
        for (uint32_t i = 0; i < result; ++i)
            if (!memory(true, ARM_LONG, 8+i, 19, spill+i*8)) return false;
        uint32_t outgoing = 0;
        Placement loc{0,0,0,job->linux_abi != 0};
        if (stack_call) {
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t t = pending[mark.first+i].type;
                if (arm_record(t)) record_location(t,loc,type.variadic == ARM_ELLIPSIS && i >= type.arity);
                else loc.next(t,type.variadic == ARM_ELLIPSIS && i >= type.arity);
            }
            outgoing = (loc.bytes+15) & ~15u;
            if (outgoing >= 4096) return false;
            if (outgoing && !p.emit(0xd10003ffu | (outgoing << 10))) return false;
            loc = Placement{0,0,0,job->linux_abi != 0};
            for (uint32_t i = 0; i < count; ++i) {
                auto arg = pending[mark.first+i];
                uint32_t t = arg.type;
                uint32_t from = arg.end-staged_size(t);
                if (arm_record(t)) {
                    if (!frame_address(15,from) || !transfer_record(t,15,loc,false,type.variadic == ARM_ELLIPSIS && i >= type.arity)) return false;
                    continue;
                }
                if (!job->linux_abi && type.variadic == ARM_ELLIPSIS && i >= type.arity) t = ARM_LONG;
                uint32_t dst = loc.next(t, type.variadic == ARM_ELLIPSIS && i >= type.arity);
                uint32_t reg = dst < 8 && !arm_fp(t) ? dst : 16u;
                if (!memory(false, ARM_LONG, reg, 19, from)) return false;
                if (dst >= 8) {
                    if (!memory(true, t, 16, 31, dst-8)) return false;
                } else if (arm_fp(t) && !p.to_fp(t, 16, dst)) return false;
            }
            staged = mark.first;
        } else {
            for (uint32_t i = mark.base; i < p.depth; ++i) {
                uint32_t t = type.args[i-mark.base];
                uint32_t dst = loc.next(t);
                if (dst >= 8) return false;
                uint32_t mov = arm_wide(t) ? 0xaa0003e0u : 0x2a0003e0u;
                if (!coerce(i, t)) return false;
                if (arm_fp(t)) {
                    if (!p.to_fp(t, 8+i, dst)) return false;
                } else if (!p.emit(mov | ((8+i) << 16) | dst)) return false;
            }
        }
        uint32_t callee = 8+result;
        if (by_address(type.result)) {
            if (indirect_call && callee == 8) {
                if (!p.emit(0xaa0803f0u)) return false;
                callee = 16;
            }
            if (!frame_address(8,destination)) return false;
        }
        if (indirect_call) {
            if (!p.emit(0xd63f0000u | (callee << 5))) return false; // blr xN
        } else {
            if (p.out->calls >= site_capacity) return false;
            sites[p.out->calls++] = ArmCall{p.used, mark.site};
#ifdef GPUCC_METAL_SHADER
            if (!p.emit(arm_op(AI_CALL))) return false;
#else
            if (!p.emit(0x94000000u)) return false;
#endif
        }
        if (outgoing && !p.emit(0x910003ffu | (outgoing << 10))) return false;
        if (arm_record(type.result)) {
            Placement ret{};
            if (!frame_address(8+result, destination) ||
                (!by_address(type.result) && !transfer_record(type.result, 8+result, ret, true))) return false;
        } else if (arm_fp(type.result)) {
            if (!p.from_fp(type.result, 0, 8+result)) return false;
        } else if (type.result != ARM_VOID &&
            !p.move_reg(arm_wide(type.result),8+result,0)) return false;
        for (uint32_t i = 0; i < result; ++i)
            if (!memory(false, ARM_LONG, 8+i, 19, spill+i*8)) return false;
        p.depth = result+1;
        // Only direct calls that finish an entire expression statement
        // terminate the current path. Short-circuit operands can be skipped.
        if (!indirect_call && type.terminal && !p.top && p.peek() == TK_SEMI) falls = false;
        p.values[result] = {8+result, type.result};
        return true;
    }

    bool begin_call(Mark mark) {
        if (!p.take(TK_LPAREN)) return false;
        if (p.take(TK_RPAREN)) return call(mark);
        if (p.top == ARM_OPERATORS) return false;
        marks[p.top] = mark;
        p.ops[p.top++] = TK_IDENT;
        return true;
    }
    bool callback() {
        if (!p.depth || !read(p.depth-1)) return false;
        uint32_t t = p.values[p.depth-1].type;
        if (!arm_callback(t) || t-ARM_CALLBACK >= job->callbacks) return false;
        return begin_call(Mark{no_site, p.depth, job->first_callback+(t-ARM_CALLBACK), staged});
    }

    // Parse a cast to an unnamed function pointer. Match the declarator
    // against the signatures already used by this translation unit.
    __attribute__((noinline)) uint32_t callback_cast(uint32_t result) {
        if (!p.take(TK_LPAREN) || !p.parameter_attributes(true) || !p.take(TK_STAR) || !p.take(TK_RPAREN) ||
            !p.take(TK_LPAREN)) return ARM_INVALID;
        uint16_t args[32];
        uint32_t arity = 0;
        if (p.peek() == TK_VOID && p.pos+1 < p.end && p.kind[p.pos+1] == TK_RPAREN) ++p.pos;
        else do {
            auto t = arm_pointer(p,arm_specifier(p));
            if (arity == 32 || t == ARM_VOID || t == ARM_INVALID) return ARM_INVALID;
            args[arity++] = uint16_t(t);
        } while (p.take(TK_COMMA));
        if (!p.take(TK_RPAREN)) return ARM_INVALID;
        for (uint32_t k = 0; k < job->callbacks; ++k) {
            ARM_DEVICE const auto& signature = signatures[job->first_callback+k];
            if (signature.result != result || signature.arity != arity || signature.variadic) continue;
            uint32_t n = 0;
            while (n < arity && args[n] == signature.args[n]) ++n;
            if (n == arity) return ARM_CALLBACK+k;
        }
        return ARM_INVALID;
    }

    // Darwin va_list is a pointer to the next stack argument.
    __attribute__((noinline)) bool varargs(uint8_t op) {
        if (job->linux_abi) return false;
        if (!p.take(TK_LPAREN) || p.peek() != TK_IDENT || p.depth == 8) return false;
        uint32_t i = lookup(p.pos++);
        if (i == live || locals[i].type != ARM_VOID+ARM_PTR || locals[i].count) return false;
        uint32_t offset = locals[i].offset;
        uint32_t r = 8+p.depth, type = ARM_VOID;
        if (op == TK_BUILTIN_VA_START) {
            if (!p.proto.variadic || !p.take(TK_COMMA) || p.peek() != TK_IDENT ||
                lookup(p.pos++) != p.nargs-1) return false;
            Placement loc{};
            for (uint32_t n = 0; n < p.nargs; ++n) {
                uint32_t t = p.proto.args[n];
                if (arm_record(t)) record_location(t,loc);
                else loc.next(t);
            }
            uint32_t base = 16 + ((loc.bytes+7) & ~7u);
            if (!p.emit(0x910003a0u | (base << 10) | r) ||
                !memory(true, ARM_LONG, r, 19, offset)) return false;
        } else if (op == TK_BUILTIN_VA_ARG) {
            if (!p.take(TK_COMMA)) return false;
            type = arm_pointer(p, arm_specifier(p));
            bool half_arg = type == ARM_HALF;
            if (half_arg) type = ARM_DOUBLE;
            if (type == ARM_INVALID || type == ARM_VOID || type == ARM_FLOAT || arm_size(type) < 4)
                return false;
            bool direct = arm_record(type) && !by_address(type);
            uint32_t bytes = direct ? staged_size(type) : 8u;
            if (!bytes || !memory(false,ARM_LONG,r,19,offset)) return false;
            if (direct && align_of(type) == 16 &&
                (!p.emit(0x91003c00u | (r << 5) | r) || !p.emit(0x927cec00u | (r << 5) | r))) return false;
            if (!p.emit(0x91000010u | (bytes << 10) | (r << 5)) ||
                !memory(true,ARM_LONG,16,19,offset) || (!direct && !memory(false,type,r,r))) return false;
            if (half_arg) {
                if (!p.to_fp(ARM_DOUBLE,r,16) || !p.emit(0x1e63c210u) || !p.from_fp(ARM_HALF,16,r))
                    return false;
                type = ARM_HALF;
            }
        } else if (op == TK_BUILTIN_VA_COPY) {
            if (!p.take(TK_COMMA) || p.peek() != TK_IDENT) return false;
            uint32_t j = lookup(p.pos++);
            if (j == live || locals[j].type != ARM_VOID+ARM_PTR || locals[j].count ||
                !memory(false, ARM_LONG, r, 19, locals[j].offset) ||
                !memory(true, ARM_LONG, r, 19, offset)) return false;
        } else if (op != TK_BUILTIN_VA_END) return false;
        p.values[p.depth++] = {r, type};
        return p.take(TK_RPAREN);
    }

    // The instruction limit keeps conditional branch spans below 1 MiB.
    uint32_t branch(uint32_t from, uint32_t to) const {
#ifdef GPUCC_METAL_SHADER
        return AI_JUMP | ((to-from) & 0xffffffu);
#else
        return 0x14000000u | ((to-from) & 0x03ffffffu);
#endif
    }
    void patch_test(uint32_t from) {
        p.words[from] |= ((p.used-from) & 0x7ffffu) << 5;
    }
    static bool assignment(uint8_t op) { return op >= TK_ASSIGN && op <= TK_OR_ASSIGN; }
    static bool swap_op(uint8_t op) { return op >= TK_BUILTIN_BSWAP16 && op <= TK_BUILTIN_BSWAP64; }

    // Keep the address and, for postfix operations, the old value in
    // volatile scratch registers. No other expression runs during the store.
    __attribute__((noinline)) bool increment(uint8_t op, bool postfix) {
        if (!p.depth) return false;
        uint32_t i = p.depth-1, r = 8+i;
        uint32_t t = p.values[i].type & ARM_TYPE_MASK;
        if (atomic_object(t))
            return (p.values[i].type & ARM_LVALUE) && !p.values[i].bits && p.immediate(1,ARM_INT) &&
                   implicit_atomic(i,t,op == TK_INC ? ARM_ADD : ARM_SUB,postfix);
        if (integer128(t)) return pair_increment(i,t,op == TK_INC,postfix);
        if (p.values[i].bits || arm_record(t) || !(p.values[i].type & ARM_LVALUE) ||
            !p.emit(0xaa0003f1u | (r << 16)) || !memory(false, t, r, 17)) return false;
        if (postfix && !p.emit(0xaa0003f0u | (r << 16))) return false;
        p.values[i].type = t;
        if (arm_fp(t)) {
            if (!p.to_fp(t, r, 16) || !p.emit(0x1e2e1011u | p.fp_size(t)) ||
                !p.emit((op == TK_INC ? 0x1e312a10u : 0x1e313a10u) | p.fp_size(t)) ||
                !p.from_fp(t, 16, r)) return false;
        } else {
            uint32_t step = t >= ARM_PTR ? size_of(arm_pointee(t)) : 1;
            uint32_t sf = arm_wide(t) ? 0x80000000u : 0;
            if (!step) return false;
            if (step >= 4096) {
                if (!adjust_address(r,step,op == TK_DEC)) return false;
            } else if (!p.emit(sf | (op == TK_INC ? 0x11000000u : 0x51000000u) |
                               (r << 5) | r | (step << 10))) return false;
            if (arm_size(t) < 4) {
                p.values[i].type = ARM_INT;
                if (!coerce(i, t)) return false;
            }
        }
        return memory(true, t, r, 17) && (!postfix || p.emit(0xaa1003e0u | r));
    }

    bool assign(uint8_t op) {
        auto mark = marks[--p.top];
        uint32_t i = mark.base, r = i+8;
        if (mark.site) {
            // The RHS took the first spilled register. Move it above the
            // destination address and the optional compound-assignment value.
            uint32_t n = mark.site;
            if (p.depth != i+1 || i+n >= 8 || !p.move_reg(true,r+n,r)) return false;
            p.values[i+n] = {r+n,p.values[i].type,p.values[i].bits};
            for (uint32_t j = n; j; --j)
                if (!p.emit(0xf84107e0u | (r+j-1))) return false;
            if (n == 2) p.values[i+1] = {r+1,mark.signature};
            p.depth += n;
        }
        if (atomic_object(mark.signature)) {
            uint32_t kind = op == TK_ASSIGN ? ARM_STORE : op == TK_ADD_ASSIGN ? ARM_ADD :
                            op == TK_SUB_ASSIGN ? ARM_SUB : op == TK_AND_ASSIGN ? ARM_AND :
                            op == TK_OR_ASSIGN ? ARM_OR : op == TK_XOR_ASSIGN ? ARM_XOR : 0;
            return kind && !mark.first && p.depth == i+2 && implicit_atomic(i,mark.signature,kind);
        }
        if (op != TK_ASSIGN) {
            if (p.depth != i+3) return false;
            p.ops[p.top++] = compound(op);
            if (!arithmetic()) return false;
        }
        if (p.depth != i+2 || !coerce(i+1, mark.signature) ||
            !store_field(mark.signature, r, r+1, mark.first)) return false;
        --p.depth;
        p.values[i] = {r, mark.signature};
        return p.move_reg(true,r,r+1);
    }

    // Only a single MOVZ with no incoming branch at its end proves the
    // result of a test. More complicated expressions still branch normally.
    uint32_t known_truth(uint32_t i) const {
        if (!p.used || p.used == join || p.values[i].type >= ARM_VOID) return no_site;
        uint32_t w = p.instruction(p.used-1);
        if ((w & 0x7fe0001fu) != (0x52800000u | (8+i))) return no_site;
        return (w >> 5 & 65535u) != 0;
    }

    // Unreachable references must not create link-time dependencies. Keep
    // branch offsets stable, including outstanding break and goto chains.
    void drop_fixups(uint32_t first) {
        while (p.out->calls > first) {
            uint32_t word = sites[--p.out->calls].word;
            uint32_t at = word & ~(ARM_DATA_SITE | ARM_RUNTIME_SITE);
            p.words[at] = 0xd503201fu;
            if (word & ARM_DATA_SITE) p.words[at+1] = 0xd503201fu;
        }
    }

    // The common type becomes known only after the false arm. Branch to
    // the true arm's conversion at the end, so neither arm runs twice.
    bool conditional(uint32_t i) {
        auto mark = marks[--p.top];
        if (mark.base != i) return false;
        if (mark.first != no_site) drop_fixups(mark.first);
        uint32_t a = mark.signature, b = p.values[i].type;
        if (a == ARM_VOID || b == ARM_VOID) {
            p.values[i].type = ARM_VOID;
            p.words[mark.site] = branch(mark.site,p.used);
            return true;
        }
        uint32_t t = arm_common(a, b);
        if (complex_type(a) || complex_type(b)) t = complex_common(a,b);
        else if (integer128(a) || integer128(b)) {
            if (arm_fp(a) || arm_fp(b)) t = arm_fp(a) ? a : b;
            else t = a == ARM_U128 || b == ARM_U128 ? ARM_U128 : ARM_I128;
        } else if (a >= ARM_PTR || b >= ARM_PTR) {
            if (arm_fp(a) || arm_fp(b)) return false;
            t = a >= ARM_PTR ? a : b;
        }
        if (!coerce(i, t)) return false;
        if (a == t || (!arm_wide(t) && !arm_fp(a) && !arm_fp(t))) {
            p.words[mark.site] = branch(mark.site, p.used);
            return true;
        }
        uint32_t skip = p.used;
        if (!p.emit(0)) return false;
        p.words[mark.site] = branch(mark.site, p.used);
        p.values[i].type = a;
        if (!coerce(i, t)) return false;
        p.words[skip] = branch(skip, p.used);
        return true;
    }
    enum : uint8_t { stmt_test = 238, stmt_op, stmt_type, extent_op, builtin_op, atomic_op, address, indirect, cast, measure, real_part, imag_part };
    bool boundary() const {
        if (!p.top) return true;
        uint8_t op = p.ops[p.top-1];
        return op == stmt_test || op == stmt_op || op == stmt_type || op == extent_op || op == builtin_op || op == TK_BUILTIN_ALLOCA || op == TK_BUILTIN_PREFETCH || op == TK_BUILTIN_EXTRACT_RET ||
               op == atomic_op || arm_overflow_builtin(op) || op == TK_GENERIC || op == TK_BUILTIN_CHOOSE_EXPR ||
               op == TK_LBRACE || op == TK_LPAREN || op == TK_IDENT || op == TK_LBRACK || op == TK_QUEST || op == TK_BUILTIN_OBJ_SIZE || op == TK_BUILTIN_EXPECT;
    }
    uint32_t rank_op(uint8_t op) const {
        if (op == TK_LOR) return 1;
        if (op == TK_LAND) return 2;
        if (op >= address || op == TK_INC || op == TK_DEC || swap_op(op) || arm_bits_builtin(op)) return 11;
        uint32_t rank = p.precedence(op);
        return rank ? rank+2 : 0;
    }
    __attribute__((noinline)) bool reduce() {
        if (!p.depth || !p.top) return false;
        uint8_t op = p.ops[p.top-1];
        uint32_t i = p.depth-1;
        if (op == TK_INC || op == TK_DEC) { --p.top; return increment(op, false); }
        if (op == indirect) { --p.top; return dereference(); }
        if (op == real_part || op == imag_part) {
            --p.top;
            uint32_t t = p.values[i].type & ARM_TYPE_MASK;
            if (!complex_type(t) || (p.values[i].type & ARM_ARRAY)) return false;
            uint32_t fp = component(t);
            p.values[i].type = fp | ARM_LVALUE;
            return op == real_part || adjust_address(8+i,arm_size(fp),false);
        }
        if (op == address) {
            --p.top;
            uint32_t t = p.values[i].type;
            if (t & ARM_ARRAY) {
                if ((t & ARM_LVALUE) || !arm_deeper(t & ARM_TYPE_MASK)) return false;
                p.values[i].type = arm_pointer_to(t & ARM_TYPE_MASK);
                return true;
            }
            if (p.values[i].bits) return false;
            if (arm_callback(t)) return true;
            if (!(t & ARM_LVALUE) || !arm_deeper(t & ARM_TYPE_MASK)) return false;
            p.values[i].type = arm_pointer_to(t & ARM_TYPE_MASK);
            return true;
        }
        if (op == measure) {
            auto mark = marks[--p.top];
            if (mark.base != i) return false;
            uint32_t t = p.values[i].type;
            uint32_t count = p.values[i].bits;
            if ((count && (t & ARM_LVALUE) && !(t & ARM_ARRAY)) ||
                (!mark.first && count == ARM_UNKNOWN_COUNT)) return false;
            uint64_t size = mark.first ? align_of(t & ARM_TYPE_MASK) : size_of(t & ARM_TYPE_MASK);
            if (!mark.first && (t & ARM_ARRAY)) size *= count;
            if (mark.first && mark.first != no_site) size = mark.first;
            // sizeof does not execute its operand or introduce relocations.
            p.used = mark.site;
            p.out->calls = mark.signature;
            if (!mark.first && (t & ARM_LVALUE) && (t & ARM_ARRAY)) {
                uint32_t slot = count-1;
                p.values[i] = {8+i, ARM_ULONG};
                if (count & ARM_SAVED_STRIDE)
                    return memory(false,ARM_LONG,8+i,19,count & ~ARM_SAVED_STRIDE);
                return slot < live && memory(false, ARM_LONG, 8+i, 19, locals[slot].offset+16);
            }
            --p.depth;
            return size && p.immediate(size, ARM_ULONG);
        }
        if (op == cast && p.values[i].type == ARM_VOID && marks[p.top-1].signature == ARM_VOID) {
            --p.top;
            return true;
        }
        if (!(op == TK_COLON && p.values[i].type == ARM_VOID) && !read(i)) return false;
        if (op == TK_BANG) {
            uint32_t known = known_truth(i);
            if (known != no_site) {
                --p.top;
                --p.used;
                --p.depth;
                return p.immediate(!known,ARM_INT);
            }
        }
        if (assignment(op)) return assign(op);
        if (op == TK_COLON) {
            if (!conditional(i)) return false;
            join = p.used;
            return true;
        }
        if (arm_bits_builtin(op)) {
            --p.top;
            return bit_count(op,i);
        }
        if (swap_op(op)) {
            --p.top;
            uint32_t t = op == TK_BUILTIN_BSWAP16 ? ARM_USHORT :
                         op == TK_BUILTIN_BSWAP32 ? ARM_UINT : ARM_ULONG;
            uint32_t insn = t == ARM_USHORT ? 0x5ac00400u : t == ARM_UINT ? 0x5ac00800u : 0xdac00c00u;
            return coerce(i, t) && p.emit(insn | ((8+i) << 5) | (8+i));
        }
        if (op == cast) {
            p.values[i].bits = 0;
            uint32_t t = marks[--p.top].signature;
            if (vector_type(t) && vector_type(p.values[i].type)) {
                if (size_of(t) != size_of(p.values[i].type)) return false;
                p.values[i].type = t;
                return true;
            }
            if (arm_callback(t) && arm_callback(p.values[i].type)) {
                p.values[i].type = t;
                return true;
            }
            return coerce(i,t);
        }
        if (op != TK_LAND && op != TK_LOR) {
            if (rank_op(op) != 11) {
                auto mark = marks[p.top-1];
                if (mark.site == no_site) {
                    // Restore a left operand saved across a deep right subtree.
                    if (i != mark.base || i >= 7 ||
                        !p.move_reg(true,9+i,8+i) ||
                        !p.emit(0xf84107e0u | (8+i))) return false;
                    p.values[i+1] = {9+i,p.values[i].type,p.values[i].bits};
                    p.values[i] = {8+i,mark.signature,mark.first};
                    ++p.depth;
                } else if (!i || !read(i-1)) return false;
            }
            return arithmetic();
        }
        auto mark = marks[--p.top];
        if (i != mark.base || !truth(i) || !coerce(i, ARM_ULONG)) return false;
        if (mark.signature == uint32_t(op == TK_LOR)) drop_fixups(mark.first);
        patch_test(mark.site);
        uint32_t r = 8+i;
        p.values[i].type = ARM_INT;
        return p.emit(0xf100001fu | (r << 5)) && p.emit(0x1a9f07e0u | r); // cmp, cset ne
    }

    // Object-size queries keep array bounds and discard operand effects.
    // Unknown pointer provenance gives SIZE_MAX in modes 0/1, zero in 2/3.
    __attribute__((noinline)) bool object_size(uint32_t n, bool close) {
        auto mark = marks[n];
        if (p.depth != mark.base+1 || close != (mark.first != no_site)) return false;
        uint32_t i = mark.base;
        if (!close) {
            uint32_t t = p.values[i].type;
            uint32_t count = p.values[i].bits;
            uint32_t bytes = ((t & (ARM_LVALUE | ARM_UNKNOWN_EXTENT)) || !(t & ARM_ARRAY) || count == ARM_UNKNOWN_COUNT)
                           ? 0 : count * size_of(t & ARM_TYPE_MASK);
            marks[n].first = bytes | (t & ARM_SUBARRAY ? uint32_t(ARM_ARRAY_FIELD) : 0u);
            p.used = mark.site;
            p.out->calls = mark.signature;
            --p.depth;
            return true;
        }
        if (mark.first && !(mark.first & ARM_ARRAY_FIELD)) {
            p.used = mark.site;
            p.out->calls = mark.signature;
            --p.depth;
            return p.immediate(mark.first, ARM_ULONG);
        }
        if (!read(i) || !coerce(i, ARM_UINT)) return false;
        p.values[i].type = ARM_ULONG;
        uint32_t r = 8+i;
        if (mark.first && !p.emit(0xaa0003f1u | (r << 16))) return false;
        if (!p.emit(0x721f001fu | (r << 5)) || !p.emit(0xda9f13e0u | r)) return false;
        if (!mark.first) return true;
        // Only modes 1 and 3 measure the closest subobject.
        uint32_t bytes = mark.first & ~ARM_ARRAY_FIELD;
        return p.emit(0xd2800010u | ((bytes & 65535) << 5)) &&
               (bytes < 65536 || p.emit(0xf2a00010u | ((bytes >> 16) << 5))) &&
               p.emit(0x7200023fu) && p.emit(0x9a801200u | (r << 16) | r);
    }

    #include "arm64_stmt.hpp"

    // Repeated inlining at every statement site made Metal pipeline
    // compilation take seconds even for the smallest native program.
    __attribute__((noinline)) bool expression(bool discard = false, uint32_t initializer = no_site,
                                              uint32_t delta = 0, bool unevaluated = false,
                                              bool continuation = false) {
        uint32_t base = continuation ? 0 : p.depth, floor = p.top;
        bool operand = !continuation;
        if (initializer != no_site && !start_record(locals[initializer].type, initializer, delta)) return false;
        uint32_t blocks = 0;
        while (p.pos < p.end && (blocks || p.peek() != TK_SEMI)) {
            uint8_t op = p.peek();
#ifdef GPUCC_METAL_SHADER
            if (arm_parallel && operand && p.pos == tree_start) {
                tree_start = no_site;
                if (tree_worker) {
                    if (!blocks && !has_vla && p.depth <= 4) tree_locals();
                    return false; // stop prefix replay, no standalone function
                }
                if (finish_tree()) {
                    operand = false;
                    continue;
                }
            }
#endif
            if (operand && op == TK_EXTENSION) { ++p.pos; continue; }
            if (blocks && operand && p.top > floor && p.ops[p.top-1] == stmt_op &&
                marks[p.top-1].first == stmt_start) {
                if (!statement_item(operand)) return false;
                if (!operand) --blocks;
                continue;
            }
            if (op == TK_SEMI) {
                while (p.top > floor && !boundary()) if (!reduce()) return false;
                if (p.top > floor && p.ops[p.top-1] == stmt_test) {
                    if (operand || !finish_statement_test()) return false;
                    operand = true;
                    continue;
                }
                if (p.top == floor || p.ops[p.top-1] != stmt_op || !statement_end(operand)) return false;
                if (!operand) --blocks;
                continue;
            }
            if (operand && op == TK_LPAREN && p.pos+1 < p.end && p.kind[p.pos+1] == TK_LBRACE) {
                if (p.top == ARM_OPERATORS || p.depth == 8) return false;
                p.pos += 2;
                statement_regions[p.top] = p.pos;
                marks[p.top] = Mark{level,p.depth,live,stmt_start};
                p.ops[p.top++] = stmt_op;
                ++blocks;
                continue;
            }
            if (operand && op == TK_LBRACE && p.top > floor && p.ops[p.top-1] == TK_LBRACE) {
                auto m = marks[p.top-1];
                if (m.signature & ARM_ARRAY) {
                    uint32_t t = m.signature & ARM_TYPE_MASK;
                    if (!arm_record(t) || m.first >= (m.base >> 4) || p.top == ARM_OPERATORS) return false;
                    ++p.pos;
                    marks[p.top] = Mark{m.site+m.first*size_of(t),p.depth,t,0};
                    p.ops[p.top++] = TK_LBRACE;
                    if (!designator(p.top-1)) return false;
                    continue;
                }
                if (!arm_record(m.signature)) return false;
                ARM_DEVICE const auto& layout = records[m.signature-ARM_RECORD];
                if (m.first >= layout.count || p.top == ARM_OPERATORS) return false;
                auto f = fields[layout.first_field+m.first];
                ++p.pos;
                if (f.bits & ARM_ARRAY_FIELD) {
                    if (!begin_member_array(f,m.site+f.offset)) return false;
                    continue;
                }
                if (f.bits || !arm_record(f.type)) return false;
                marks[p.top] = Mark{m.site+f.offset, p.depth, f.type, 0};
                p.ops[p.top++] = TK_LBRACE;
                if (!designator(p.top-1)) return false;
                continue;
            }
            if (!operand && op == TK_LPAREN) {
                if (!callback()) return false;
                operand = p.top && p.ops[p.top-1] == TK_IDENT && p.kind[p.pos-1] == TK_LPAREN;
                continue;
            }
            if (!operand && op == TK_COLON) {
                while (p.top > floor && !boundary()) if (!reduce()) return false;
                if (p.top == floor || p.ops[p.top-1] != TK_QUEST) return false;
                auto mark = marks[p.top-1];
                if (p.depth != mark.base+1 || (p.values[mark.base].type != ARM_VOID && !read(mark.base))) return false;
                --p.depth;
                p.ops[p.top-1] = TK_COLON;
                if (mark.signature == 0) drop_fixups(mark.first);
                marks[p.top-1] = Mark{p.used, mark.base, p.values[mark.base].type,
                                      mark.signature == 1 ? p.out->calls : no_site};
                if (!p.emit(0)) return false;
                patch_test(mark.site);
                ++p.pos;
                operand = true;
                continue;
            }
            if (op == TK_RPAREN || op == TK_COMMA || op == TK_RBRACK || op == TK_RBRACE) {
                if (operand) return false;
                while (p.top > floor && !boundary()) if (!reduce()) return false;
                if (p.top == floor) break;
                uint8_t group = p.ops[p.top-1];
                if (group == stmt_test) {
                    if (!finish_statement_test()) return false;
                    operand = true;
                    continue;
                }
                if (group == stmt_type) {
                    if (!finish_statement_type()) return false;
                    operand = true;
                    continue;
                }
                if (group == stmt_op) {
                    if (op != TK_COMMA || marks[p.top-1].first != no_site ||
                        p.depth != marks[p.top-1].base+1) return false;
                    --p.depth;
                    ++p.pos;
                    operand = true;
                    continue;
                }
                if (group == TK_GENERIC) {
                    auto mark = marks[--p.top];
                    if (p.depth != mark.base+1 || !read(mark.base) || !p.take(TK_COMMA)) return false;
                    p.used = mark.site;
                    p.out->calls = mark.signature;
                    --p.depth;
                    if (!selection(true,p.values[mark.base].type)) return false;
                    operand = true;
                    continue;
                }
                if (group == TK_BUILTIN_CHOOSE_EXPR) {
                    auto mark = marks[--p.top];
                    if (p.depth != mark.base+1 || p.pos != mark.signature || !skip_to(mark.site)) return false;
                    continue;
                }
                if (group == TK_BUILTIN_ALLOCA || group == TK_BUILTIN_PREFETCH || group == TK_BUILTIN_EXTRACT_RET) {
                    uint32_t i = marks[--p.top].base;
                    if (!stack_builtin(i,group)) return false;
                    continue;
                }
                if (group == extent_op) {
                    auto m = marks[--p.top];
                    if (!p.take(TK_RBRACK) || !p.take(TK_RPAREN) || p.depth != m.base+1 ||
                        !read(m.base) || p.values[m.base].type >= ARM_VOID ||
                        !coerce(m.base,ARM_ULONG)) return false;
                    if (m.signature != 1 && (!p.immediate(m.signature,ARM_ULONG) ||
                        p.top == ARM_OPERATORS)) return false;
                    if (m.signature != 1) {
                        p.ops[p.top++] = TK_STAR;
                        if (!p.reduce()) return false;
                    }
                    continue;
                }
                if (group == builtin_op) {
                    auto m = marks[p.top-1];
                    if (m.signature == ARM_LOG_FORMAT) {
                        if (!log_argument(m,operand)) return false;
                    } else if (m.signature >= ARM_NEON) {
                        if (!neon_argument(m,operand)) return false;
                    } else if (m.signature >= ARM_ROL32 && m.signature <= ARM_ROR64 && p.depth == m.base+1) {
                        if (!p.take(TK_COMMA) || !read(m.base)) return false;
                        operand = true;
                    } else {
                        if (!p.take(TK_RPAREN) || !special_value(m)) return false;
                        --p.top;
                    }
                    continue;
                }
                if (group == atomic_op) {
                    auto mark = marks[p.top-1];
                    if (p.depth <= mark.base || !read(p.depth-1)) return false;
                    if (p.depth < mark.base+mark.first) {
                        if (!p.take(TK_COMMA)) return false;
                        operand = true;
                    } else {
                        if (!atomic_access(mark.signature,mark.base)) return false;
                        --p.top;
                    }
                    continue;
                }
                if (arm_overflow_builtin(group)) {
                    auto mark = marks[p.top-1];
                    if (op == TK_COMMA) {
                        if (p.depth != mark.base+mark.first+1 || mark.first >= 2 || !read(p.depth-1)) return false;
                        ++marks[p.top-1].first;
                        operand = true;
                    } else if (op == TK_RPAREN && mark.first == 2 && overflow(group,mark.base)) --p.top;
                    else return false;
                    ++p.pos;
                    continue;
                }
                if (group == TK_BUILTIN_EXPECT) {
                    // The prediction hint does not change the value of
                    // the first argument, converted to Darwin long.
                    auto mark = marks[--p.top];
                    if (p.depth != mark.base+1 || !read(mark.base) || !coerce(mark.base, ARM_LONG) ||
                        !p.take(TK_COMMA)) return false;
                    p.take(TK_MINUS);
                    if (p.peek() != TK_INT && p.peek() != PENDING_LITERAL) return false;
                    auto hint = arm_number(p.src+p.off[p.pos],p.len[p.pos]);
                    ++p.pos;
                    if (hint.type == ARM_INVALID || !p.take(TK_RPAREN)) return false;
                    continue;
                }
                if (group == TK_LBRACE) {
                    if (op != TK_COMMA && op != TK_RBRACE) return false;
                    ++p.pos;
                    operand = op == TK_COMMA && !p.take(TK_RBRACE);
                    uint32_t type = marks[p.top-1].signature;
                    if (type & ARM_ARRAY) {
                        if (!member_array_element(!operand)) return false;
                    } else if (!(arm_record(type) ? record_element(!operand) : literal_element(!operand))) return false;
                    continue;
                }
                if (op == TK_RBRACE) return false;
                if (op == TK_COMMA) {
                    if (group == TK_BUILTIN_OBJ_SIZE) {
                        if (!object_size(p.top-1, false)) return false;
                    } else if (group == TK_LPAREN || group == TK_LBRACK || group == TK_QUEST) {
                        if (p.depth <= base || (group == TK_QUEST && p.depth != marks[p.top-1].base+1)) return false;
                        --p.depth;
                    } else if (group != TK_IDENT || !argument(marks[p.top-1])) return false;
                    operand = true;
                } else if (op == TK_RBRACK) {
                    if (group != TK_LBRACK) return false;
                    p.ops[p.top-1] = TK_PLUS;
                    if (!reduce() || !dereference()) return false;
                } else {
                    if (group == TK_LBRACK || group == TK_QUEST) return false;
                    --p.top;
                    if (group == TK_IDENT && !call(marks[p.top])) return false;
                    if (group == TK_BUILTIN_OBJ_SIZE && !object_size(p.top, true)) return false;
                }
                ++p.pos;
                continue;
            }
            uint32_t id = p.pos++;
            if (operand && op == TK_IDENT && p.len[id] == 8 && p.src[p.off[id]] == '_' &&
                (arm_word(p.src+p.off[id],8,"__real__") || arm_word(p.src+p.off[id],8,"__imag__"))) {
                if (p.top == ARM_OPERATORS) return false;
                p.ops[p.top++] = p.src[p.off[id]+2] == 'r' ? real_part : imag_part;
                continue;
            }
            if (operand && op == TK_BUILTIN_TYPES_COMPAT) {
                if (!p.take(TK_LPAREN)) return false;
                uint32_t a = arm_pointer(p,arm_specifier(p));
                if (a == ARM_INVALID || !p.take(TK_COMMA)) return false;
                uint32_t b = arm_pointer(p,arm_specifier(p));
                if (b == ARM_INVALID || !p.take(TK_RPAREN) || !p.immediate(a == b,ARM_INT)) return false;
                operand = false;
                continue;
            }
            if (operand && (op == TK_BUILTIN_CONSTANT_P || op == TK_BUILTIN_CHOOSE_EXPR)) {
                while (binding < job->bindings && refs[binding].token < id) ++binding;
                if (binding == job->bindings) return false;
                auto ref = refs[binding++];
                if (ref.token != id || ref.index != ARM_EVAL || ref.upper > p.end) return false;
                p.pos = ref.upper;
                if (op == TK_BUILTIN_CHOOSE_EXPR) {
                    if (!selection(false,ref.type)) return false;
                } else {
                    if (!p.immediate(ref.type,ARM_INT)) return false;
                    operand = false;
                }
                continue;
            }
            if (operand && op == TK_BUILTIN_OFFSETOF) {
                if (!p.take(TK_LPAREN)) return false;
                uint32_t t = arm_specifier(p), offset = 0;
                if (!p.take(TK_COMMA)) return false;
                do {
                    if (p.peek() != TK_IDENT) return false;
                    auto index = member_index(t,p.pos++);
                    if (index == no_site) return false;
                    auto f = fields[records[t-ARM_RECORD].first_field+index];
                    if (f.bits && !(f.bits & ARM_ARRAY_FIELD)) return false;
                    offset += f.offset;
                    t = f.type;
                    if (p.take(TK_LBRACK)) {
                        if (!(f.bits & ARM_ARRAY_FIELD) || (p.peek() != TK_INT && p.peek() != PENDING_LITERAL))
                            return false;
                        auto at = arm_number(p.src+p.off[p.pos],p.len[p.pos]);
                        ++p.pos;
                        if (at.type == ARM_INVALID || at.value > (f.bits & ~ARM_ARRAY_FIELD) ||
                            !p.take(TK_RBRACK)) return false;
                        offset += uint32_t(at.value)*size_of(t);
                    } else if (f.bits && p.peek() == TK_DOT) return false;
                } while (p.take(TK_DOT));
                if (!p.take(TK_RPAREN) || !p.immediate(offset,ARM_ULONG)) return false;
                operand = false;
                continue;
            }
            if (operand && (op == TK_BUILTIN_INF || op == TK_BUILTIN_NAN)) {
                auto number = arm_special_real(p,id);
                if (!p.immediate(number.value,number.type)) return false;
                operand = false;
                continue;
            }
            if (operand && (op == TK_BUILTIN_TRAP || op == TK_BUILTIN_UNREACHABLE)) {
                if (!p.take(TK_LPAREN) || !p.take(TK_RPAREN) || p.depth == 8 ||
                    !p.emit(0xd4200020u)) return false;
                p.values[p.depth] = {8+p.depth,ARM_VOID};
                ++p.depth;
                operand = false;
                continue;
            }
            if (operand && (op == TK_BUILTIN_RET_ADDR || op == TK_BUILTIN_FRAME_ADDR)) {
                if (!frame_builtin(op)) return false;
                operand = false;
                continue;
            }
            if (operand && (op == TK_BUILTIN_OBJ_SIZE || op == TK_BUILTIN_EXPECT ||
                            op == TK_BUILTIN_ALLOCA || op == TK_BUILTIN_PREFETCH || op == TK_BUILTIN_EXTRACT_RET ||
                            arm_overflow_builtin(op) || op == TK_GENERIC)) {
                if (!p.take(TK_LPAREN) || p.top == ARM_OPERATORS) return false;
                marks[p.top] = Mark{p.used, p.depth, p.out->calls, arm_overflow_builtin(op) ? 0u : no_site};
                p.ops[p.top++] = op;
                continue;
            }
            if (operand && op >= TK_BUILTIN_VA_START && op <= TK_BUILTIN_VA_COPY) {
                if (!varargs(op)) return false;
                operand = false;
                continue;
            }
            if (operand && arm_memory_builtin(op)) {
                if (target >= job->targets ||
                    !begin_call(Mark{id,p.depth,job->first_target+target++,staged})) return false;
                operand = p.kind[p.pos-1] == TK_LPAREN;
                continue;
            }
            if (operand && (op == TK_IDENT || op == TK_INT || op == PENDING_LITERAL ||
                            op == TK_STR || op == TK_FLOAT || op == TK_CHAR)) {
                if (p.depth == 8) return false;
                if (op == TK_FLOAT || op == TK_STR) {
                    if (!global_value(id)) return false;
                    if (op == TK_STR) while (p.take(TK_STR)) {}
                } else if (op != TK_IDENT) {
                    if (op == PENDING_LITERAL) {
                        auto number = arm_number(p.src + p.off[id], p.len[id],p.plain_char);
                        if (number.type == ARM_INVALID) {
                            if (!global_value(id)) return false;
                        } else if (!p.immediate(number.value, number.type)) return false;
                    } else if (!p.literal(id)) return false;
                } else if (p.peek() == TK_LPAREN) {
                    if (target >= job->targets) return false;
                    uint32_t sig = job->first_target+target++;
                    auto slot = lookup(id);
                    uint32_t result = signatures[sig].result;
                    if (result & ARM_INTRINSIC) {
                        if (!p.take(TK_LPAREN) || p.top == ARM_OPERATORS) return false;
                        if (result == ARM_INFL) {
                            if (!p.take(TK_RPAREN) || !p.immediate(0x7ff0000000000000ull,ARM_DOUBLE)) return false;
                            operand = false;
                            continue;
                        }
                        if (result == ARM_LOG_SIZE) {
                            auto size = signatures[sig].args[6];
                            if (!skip_to(p.pos+signatures[sig].args[7]) || !p.immediate(size,ARM_ULONG)) return false;
                            operand = false;
                            continue;
                        }
                        bool indexed = result >= ARM_NEON || result == ARM_LOG_FORMAT;
                        marks[p.top] = Mark{indexed ? sig : p.used,p.depth,result,p.out->calls};
                        p.ops[p.top++] = builtin_op;
                        continue;
                    }
                    if (result & ARM_ATOMIC) {
                        if (!p.take(TK_LPAREN)) return false;
                        uint32_t kind = result & ARM_ATOMIC_KIND;
                        if (kind == ARM_FENCE || kind == ARM_SIGNAL_FENCE) {
                            if (!atomic_fence(result)) return false;
                            operand = false;
                        } else {
                            if (p.top == ARM_OPERATORS) return false;
                            uint32_t n = kind == ARM_LOAD || kind == ARM_CLEAR || kind == ARM_TEST_SET ? 1 :
                                         kind == ARM_CAS || kind == ARM_CAS_VALUE ? 3 : 2;
                            marks[p.top] = Mark{0,p.depth,result,n};
                            p.ops[p.top++] = atomic_op;
                        }
                        continue;
                    }
                    if (slot != live || result == ARM_INVALID) {
                        if (!(slot == live ? global_value(id) : value(slot, id)) || !callback()) return false;
                    } else if (!begin_call(Mark{id, p.depth, sig, staged})) return false;
                    operand = p.kind[p.pos-1] == TK_LPAREN;
                    continue;
                } else {
                    auto slot = lookup(id);
                    if (!(slot == live ? global_value(id) : value(slot, id))) return false;
                }
                operand = false;
                continue;
            }
            if (operand) {
                if (op == TK_MINUS) op = p.neg;
                else if (op == TK_PLUS) op = p.plus;
                else if (op == TK_AMP) op = address;
                else if (op == TK_STAR) op = indirect;
                else if (op == TK_SIZEOF || op == TK_ALIGNOF || (op == TK_LPAREN && (p.peek() == TK_ATTRIBUTE || p.type_at(p.pos)))) {
                    bool size = op == TK_SIZEOF || op == TK_ALIGNOF;
                    if (size && (p.peek() != TK_LPAREN || p.pos+1 >= p.end || !p.type_at(p.pos+1))) {
                        if (p.top == ARM_OPERATORS) return false;
                        uint32_t align = op == TK_ALIGNOF ? no_site : 0u;
                        if (align && p.pos+2 < p.end && p.peek() == TK_LPAREN &&
                            p.kind[p.pos+1] == TK_IDENT && p.kind[p.pos+2] == TK_RPAREN) {
                            auto slot = lookup(p.pos+1);
                            if (slot < live && locals[slot].type != static_storage) {
                                if (locals[slot].alignment) align = locals[slot].alignment;
                            } else {
                                while (binding < job->bindings && refs[binding].token < id) ++binding;
                                if (binding < job->bindings && refs[binding].token == id &&
                                    refs[binding].index == ARM_EVAL) align = refs[binding++].type;
                            }
                        }
                        marks[p.top] = Mark{p.used, p.depth, p.out->calls, align};
                        op = measure;
                    } else {
                        if (size) ++p.pos;
                        if (!p.parameter_attributes(true)) return false;
                        uint32_t spec = p.pos;
                        uint32_t t = arm_pointer(p, arm_specifier(p));
                        if (p.peek() == TK_LPAREN && t != ARM_INVALID) {
                            uint32_t after = 0, callback_type = p.nested_type(p.pos,after);
                            if (callback_type == ARM_INVALID) t = callback_cast(t);
                            else { t = callback_type; p.pos = after; }
                        }
                        if (t == ARM_INVALID) return false;
                        if (size && op == TK_SIZEOF && variable_alias(t)) {
                            uint32_t r = 8+p.depth;
                            if (p.depth == 8 || !p.take(TK_RPAREN) || !load_bound(t,r)) return false;
                            p.values[p.depth++] = {r,ARM_ULONG};
                            operand = false;
                            continue;
                        }
                        if (size) {
                            uint64_t bytes = op == TK_ALIGNOF ? align_of(t) : size_of(t);
                            if (op == TK_ALIGNOF && p.specified_align(spec,t)) bytes = p.specified_align(spec,t);
                            bool dynamic = false;
                            while (p.take(TK_LBRACK)) {
                                uint32_t count;
                                while (binding < job->bindings && refs[binding].token < p.pos-1) ++binding;
                                if (binding < job->bindings && refs[binding].token == p.pos-1 &&
                                    refs[binding].index == ARM_EVAL) {
                                    auto bound = refs[binding++];
                                    count = bound.type;
                                    p.pos = bound.upper;
                                } else if (p.pos+1 < p.end && p.kind[p.pos+1] == TK_RBRACK &&
                                           (p.peek() == TK_INT || p.peek() == PENDING_LITERAL)) {
                                    if (!constant_argument(count,0xffffffffu)) return false;
                                } else {
                                    if (op != TK_SIZEOF || !bytes || bytes > 0xffffffffu ||
                                        p.top == ARM_OPERATORS) return false;
                                    marks[p.top] = Mark{0,p.depth,uint32_t(bytes),0};
                                    p.ops[p.top++] = extent_op;
                                    dynamic = true;
                                    break;
                                }
                                if (!count || !p.take(TK_RBRACK)) return false;
                                if (op == TK_SIZEOF) {
                                    // Avoid an unsupported 64-bit multiply-with-overflow in the Metal compiler.
                                    uint64_t lo = uint64_t(uint32_t(bytes))*count;
                                    uint64_t hi = (bytes >> 32)*count + (lo >> 32);
                                    if (hi >> 32) return false;
                                    bytes = (hi << 32) | uint32_t(lo);
                                }
                            }
                            if (dynamic) continue;
                            if (!bytes || !p.take(TK_RPAREN) || !p.immediate(bytes,ARM_ULONG)) return false;
                            operand = false;
                            continue;
                        }
                        uint32_t length = 0;
                        if (p.take(TK_LBRACK)) {
                            length = no_site;
                            while (binding < job->bindings && refs[binding].token < p.pos-1) ++binding;
                            if (binding < job->bindings && refs[binding].token == p.pos-1 &&
                                refs[binding].index == ARM_EVAL) {
                                auto bound = refs[binding++];
                                length = bound.type;
                                if (!length || length > frame_limit) return false;
                                p.pos = bound.upper;
                            } else if (p.peek() != TK_RBRACK && (!constant_argument(length,frame_limit) || !length))
                                return false;
                            if (!p.take(TK_RBRACK)) return false;
                        }
                        if (!p.take(TK_RPAREN)) return false;
                        if (!length && p.peek() == TK_LBRACE && arm_record(t) && !records[t-ARM_RECORD].count) {
                            auto row = fields[records[t-ARM_RECORD].first_field];
                            if (!(row.bits & ARM_ARRAY_FIELD)) return false;
                            length = row.bits & ~ARM_ARRAY_FIELD;
                            t = row.type;
                        }
                        if (length || (p.peek() == TK_LBRACE && !arm_record(t))) {
                            if (!start_literal(t,length)) return false;
                            continue;
                        }
                        if (arm_record(t) && !integer128(t) &&
                            (p.peek() == TK_LBRACE || (!complex_type(t) && !vector_type(t)))) {
                            if (!start_record(t, no_site)) return false;
                            continue;
                        }
                        if (p.top == ARM_OPERATORS) return false;
                        marks[p.top] = Mark{0, 0, t};
                        op = cast;
                    }
                } else if (swap_op(op) || arm_bits_builtin(op)) {
                    if (p.peek() != TK_LPAREN) return false;
                } else if (op != TK_LPAREN && op != TK_TILDE && op != TK_BANG &&
                           op != TK_INC && op != TK_DEC) return false;
            } else {
                if (op == TK_DOT || op == TK_ARROW) {
                    if (!member(op == TK_ARROW)) return false;
                    continue;
                }
                if (op == TK_INC || op == TK_DEC) {
                    if (!increment(op, true)) return false;
                    continue;
                }
                if (op == TK_LBRACK && p.depth) {
                    ARM_THREAD auto& v = p.values[p.depth-1];
                    uint32_t type = v.type & ARM_TYPE_MASK;
                    if (!(v.type & ARM_ARRAY) && arm_record(type)) {
                        ARM_DEVICE const auto& layout = records[type-ARM_RECORD];
                        if (layout.hfa < ARM_DREG || layout.size != arm_hfa_width(layout.hfa) ||
                            !layout.count || arm_record(fields[layout.first_field].type)) return false;
                        v.type = fields[layout.first_field].type | ARM_ARRAY;
                        v.bits = layout.count;
                    }
                }
                if (op != TK_LBRACK) {
                    uint32_t rank = rank_op(op);
                    if ((!rank && !assignment(op) && op != TK_QUEST) || rank == 11) return false;
                    while (p.top > floor && !boundary()) {
                        uint8_t prior = p.ops[p.top-1];
                        if (rank_op(prior) < rank || assignment(prior) ||
                            (prior == TK_COLON && op == TK_QUEST)) break;
                        if (!reduce()) return false;
                    }
                }
                operand = true;
            }
            if (p.top == ARM_OPERATORS) return false;
            if (assignment(op)) {
                if (p.depth <= base || p.depth == 8 || !(p.values[p.depth-1].type & ARM_LVALUE))
                    return false;
                uint32_t t = p.values[p.depth-1].type & ARM_TYPE_MASK;
                uint32_t bits = p.values[p.depth-1].bits;
                marks[p.top] = Mark{0, p.depth-1, t, bits};
                if (op != TK_ASSIGN && !atomic_object(t)) {
                    uint32_t reg = 8+p.depth;
                    if (integer128(t) || complex_type(t) || vector_type(t)) {
                        if (!p.move_reg(true,reg,reg-1)) return false;
                    } else if (arm_record(t) || !memory(false, t, reg, reg-1) || !extract(t, reg, bits)) return false;
                    p.values[p.depth++] = {reg, t};
                }
                // Right-associative chains may retain many addresses before
                // reaching a subscript or call. Keep headroom for the RHS.
                if (p.depth >= 5) {
                    uint32_t i = marks[p.top].base;
                    if (p.depth == 8) return false;
                    marks[p.top].site = p.depth-i;
                    for (uint32_t j = i; j < p.depth; ++j)
                        if (!p.emit(0xf81f0fe0u | (8+j))) return false;
                    p.depth = i;
                }
            } else if (op == TK_QUEST || op == TK_LAND || op == TK_LOR) {
                if (p.depth <= base || !read(p.depth-1) || !truth(p.depth-1)) return false;
                uint32_t known = known_truth(p.depth-1);
                // GNU omitted middle operand. Keep the evaluated value in
                // its register on the taken path, including side effects.
                if (op == TK_QUEST && p.peek() == TK_COLON) {
                    auto t = p.values[p.depth-1].type;
                    if (arm_fp(t) || arm_record(t)) return false;
                    marks[p.top] = Mark{p.used,p.depth-1,known,p.out->calls};
                    if (!p.emit((arm_wide(t) ? 0xb4000000u : 0x34000000u) | (7+p.depth))) return false;
                    p.ops[p.top++] = op;
                    operand = false;
                    continue;
                }
                if (!coerce(p.depth-1, ARM_ULONG)) return false;
                marks[p.top] = Mark{p.used, --p.depth, known, p.out->calls};
                if (!p.emit((op == TK_LOR ? 0xb5000000u : 0xb4000000u) | (8+p.depth)))
                    return false;
            } else if (op == TK_LBRACK || (p.precedence(op) && p.precedence(op) < 9)) {
                marks[p.top] = Mark{};
                if (p.depth >= 5) {
                    uint32_t i = p.depth-1;
                    if (!read(i) || !p.emit(0xf81f0fe0u | (8+i))) return false;
                    marks[p.top] = Mark{no_site,i,p.values[i].type,p.values[i].bits};
                    --p.depth;
                }
            }
            p.ops[p.top++] = op;
        }
        if (operand) return false;
        while (p.top > floor) if (boundary() || !reduce()) return false;
        vector_end = 0;
        return p.depth == base+1 && (unevaluated || (discard && p.values[base].type == ARM_VOID) || read(base));
    }

    // Local sizeof expressions become constant only after resolving local
    // types. Recognize straight-line arithmetic on small, nonnegative
    // immediates in x8 and x9. Any load, branch or other operation keeps
    // the runtime bound, as does overflow beyond the fixed frame limit.
    uint32_t fixed_bound(uint32_t start) const {
        uint32_t left = no_site, right = no_site;
        for (uint32_t i = start; i < p.used; ++i) {
            uint32_t insn = p.instruction(i);
            if ((insn & 0x7fe0001eu) == 0x52800008u) {
                uint32_t n = (insn >> 5) & 65535;
                if (left == no_site && !(insn & 1)) left = n;
                else if (left != no_site && right == no_site && (insn & 1)) right = n;
                else return no_site;
            } else if (insn == 0x93407d08u && left != no_site) continue; // sxtw x8,w8
            else if (insn == 0x93407d29u && right != no_site) continue;
            else {
                if (left == no_site || right == no_site) return no_site;
                if (insn == 0x9ac90908u && right) left /= right;
                else if (insn == 0x8b090108u) left += right;
                else if (insn == 0xcb090108u && left >= right) left -= right;
                else if (insn == 0x9b097d08u && (!right || left <= frame_limit/right)) left *= right;
                else return no_site;
                if (left > frame_limit) return no_site;
                right = no_site;
            }
        }
        return right == no_site ? left : no_site;
    }

    // The candidate base is in x16 (VLA) or x19 (fixed frame).
    // Round down before moving SP and touch intervening Darwin stack
    // pages. x17 is scratch, so incoming registers and x8 survive.
    bool align_stack(uint32_t reg, uint32_t alignment, bool probe) {
        uint32_t shift = 4;
        while ((1u << shift) < alignment) ++shift;
        if (!p.emit(0x92400000u | ((64-shift) << 16) | ((63-shift) << 10) |
                    (reg << 5) | reg)) return false; // and xN,xN,#-alignment
        if (probe && (!p.emit(0xcb2063f1u | (reg << 16)) || // sub x17,sp,xN
                      !p.emit(0xf140123fu) || !p.emit(0x54000089u) ||
                      !p.emit(0xd14013ffu) || !p.emit(0xf90003ffu) ||
                      !p.emit(0x17fffffbu))) return false;
        return p.emit(0x9100001fu | (reg << 5)); // mov sp,xN
    }

    // A VLA's local slot can be reused by a sibling block. Keep a
    // permanent parent link and saved-SP offset in two words at the end
    // of this function's output slice. Only p.used words reach Mach-O.
    uint32_t array_scope(uint32_t first = 0) const {
        if (has_vla)
            for (uint32_t i = live; i > first; --i)
                if (locals[i-1].type & dynamic_array) return locals[i-1].count;
        return 0;
    }
    // Preserve the fixed frame in x19 while SP tracks the most recent
    // variable-length allocation and outgoing call arguments.
    // Evaluate the bound once, before the body or allocation. An outer
    // count in x8 stays live while the expression parser computes x9.
    __attribute__((noinline)) bool save_stride(uint32_t row, uint32_t token, uint32_t offset,
                                               uint32_t limit, bool outer = false) {
        if (token+1 >= p.end) return false;
        uint32_t bytes = size_of(fields[records[row-ARM_RECORD].first_field].type);
        if (!bytes || bytes > 65535) return false;
        if (p.kind[token] == TK_IDENT && p.kind[token+1] == TK_RBRACK) {
            uint32_t index = lookup(token);
            if (index >= limit || index >= live || locals[index].count || locals[index].type >= ARM_VOID ||
                !memory(false,locals[index].type,16,19,locals[index].offset)) return false;
        } else {
            // Header layout scanning permits arithmetic without side
            // effects. Only earlier integral parameters and locals may
            // supply runtime values, never a later declaration.
            bool dynamic = false;
            for (uint32_t at = token; at < p.end && p.kind[at] != TK_RBRACK; ++at) {
                if (p.kind[at] != TK_IDENT) continue;
                auto i = lookup(at);
                dynamic = true;
                if (i >= limit || i >= live || locals[i].count || locals[i].type >= ARM_VOID) return false;
            }
            if (!dynamic) return false;
            auto resume = p.pos;
            p.pos = token;
            uint32_t base = uint32_t(outer);
            p.depth = base;
            if (!expression() || p.peek() != TK_RBRACK || p.values[base].type >= ARM_VOID ||
                !coerce(base,ARM_ULONG) || !p.emit(0xaa0003f0u | ((8+base) << 16))) return false;
            p.depth = 0;
            p.pos = resume;
        }
        if (bytes != 1 && (!p.emit(0xd2800011u | (bytes << 5)) || !p.emit(0x9b117e10u))) return false;
        return memory(true,ARM_LONG,16,19,offset);
    }

    __attribute__((noinline)) bool variable_array(uint32_t id, uint32_t t, uint32_t alignment,
                                                  uint32_t bound = no_site, bool byte_count = false) {
        if (p.peek() == TK_ASSIGN) return false;
        if (!coerce(0,ARM_ULONG)) return false;
        p.depth = 0;
        uint32_t parent = array_scope(), size = size_of(t), natural = align_of(t);
        if ((!size && !variable_row(t)) || !natural || p.used+2 > p.capacity ||
            !bind(id, dynamic_array | t, 0)) return false;
        has_vla = true;
        uint32_t offset = locals[live-1].offset;
        p.capacity -= 2;
        p.words[p.capacity] = parent;
        p.words[p.capacity+1] = offset+8;
        locals[live-1].count = p.capacity;
        if (variable_row(t)) {
            if (!save_stride(t,bound,offset+24,live-1,true) || !p.emit(0x9b107d08u)) return false;
        } else if (!byte_count && (size == 2 || size == 4 || size == 8)) {
            uint32_t shift = size == 8 ? 3 : size == 4 ? 2 : 1;
            if (!p.emit(0x8b0803e8u | (shift << 10))) return false;
        } else if (!byte_count && size != 1) {
            if (!p.emit(0xd2800010u | ((size & 65535) << 5)) ||
                (size > 65535 && !p.emit(0xf2a00010u | ((size >> 16) << 5))) ||
                !p.emit(0x9b107d08u)) return false; // mul x8,x8,x16
        }
        if (!alignment) alignment = natural;
        if (alignment < natural || alignment > frame_limit) return false;
        locals[live-1].alignment = alignment;
        return memory(true, ARM_LONG, 8, 19, offset+16) && p.emit(0x910003f0u) &&
               memory(true, ARM_LONG, 16, 19, offset+8) && p.emit(0xcb2863f0u) &&
               align_stack(16,alignment,true) && memory(true, ARM_LONG, 16, 19, offset);
    }
    bool restore_arrays(uint32_t scope) {
        if (!has_vla) return true;
        for (uint32_t i = scope; i < live; ++i)
            if (locals[i].type & dynamic_array)
                return memory(false, ARM_LONG, 16, 19, locals[i].offset+8) && p.emit(0x9100021fu);
        return true;
    }
    // Copy into the already zeroed local array. An exact fit may omit
    // the terminator. The binding includes all adjacent string tokens.
    __attribute__((noinline)) bool string_initializer(uint32_t off, uint32_t count, uint32_t t) {
        if (!global_value(p.pos++)) return false;
        while (p.take(TK_STR)) {}
        uint32_t n = p.values[0].bits;
        uint32_t width = arm_size(t);
        if (!n || n > count+1 || arm_size(p.values[0].type & ARM_TYPE_MASK) != width) return false;
        if (n > count) --n;
        n *= width;
        p.depth = 0;
        return frame_address(9,off) && frame_count(10,n) &&
               p.emit(0x3840150bu) && p.emit(0x3800152bu) &&
               p.emit(0xf100054au) && p.emit(0x54ffffa1u);
    }
    // Each row layout encodes one inner dimension. Keep the end index
    // of every open initializer so closing a short row skips its zero tail.
    // The caller has already cleared the whole array.
    __attribute__((noinline)) bool row_initializer(uint32_t slot) {
        auto v = locals[slot];
        uint32_t widths[17], ends[17];
        uint32_t t = v.type, dimensions = 1;
        while (arm_record(t) && !records[t-ARM_RECORD].count) {
            auto row = fields[records[t-ARM_RECORD].first_field];
            if (!(row.bits & ARM_ARRAY_FIELD) || dimensions >= 17) return false;
            widths[dimensions++] = row.bits & ~ARM_ARRAY_FIELD;
            t = row.type;
        }
        if (arm_record(t) || !v.count || !arm_size(t)) return false;
        uint32_t span = 1;
        for (uint32_t i = dimensions-1; i; --i) {
            uint32_t count = widths[i];
            widths[i] = span;
            span *= count;
        }
        widths[0] = span;
        ends[0] = span*v.count;
        uint32_t depth = 0, next = 0;
        for (;;) {
            if (p.peek() != TK_RBRACE) {
                // Designators restart at the innermost enclosing brace.
                // Each subscript narrows the span of the next dimension.
                if (p.peek() == TK_LBRACK) {
                    uint32_t range = depth ? widths[depth-1] : ends[0];
                    uint32_t d = depth;
                    next = ends[depth]-range;
                    do {
                        uint32_t index;
                        if (d >= dimensions || !widths[d] || !p.take(TK_LBRACK) ||
                            !constant_argument(index,range/widths[d]-1) || !p.take(TK_RBRACK)) return false;
                        range = widths[d++];
                        next += index*range;
                    } while (p.peek() == TK_LBRACK);
                    if (!p.take(TK_ASSIGN)) return false;
                    if (p.peek() == TK_LBRACE && d != depth+1) return false;
                }
                if (next >= ends[depth]) return false;
                if (p.take(TK_LBRACE)) {
                    if (depth+1 == dimensions || next % widths[depth]) return false;
                    ends[depth+1] = next + widths[depth];
                    ++depth;
                    continue;
                }
                if (p.peek() == TK_STR && arm_char_array(t)) {
                    uint32_t width = widths[dimensions-2];
                    if (next % width || next+width > ends[depth] ||
                        !string_initializer(v.offset+next*arm_size(t),width,t)) return false;
                    next += width;
                } else {
                    if (!expression() || !coerce(0,t) ||
                        !memory(true,t,8,19,v.offset+next*arm_size(t))) return false;
                    ++next;
                    p.depth = 0;
                }
                if (p.take(TK_COMMA)) continue;
            }
            do {
                if (!p.take(TK_RBRACE)) return false;
                if (!depth) return true;
                next = ends[depth--];
            } while (!p.take(TK_COMMA));
        }
    }

    // A sole integer zero, optionally wrapped for the first subobject,
    // initializes every member and every remaining array element to zero.
    bool zero_initializer(uint32_t type, bool array) {
        uint32_t at = p.pos, depth = 0;
        while (at < p.end && p.kind[at] == TK_LBRACE) {
            if (array) array = false;
            else if (arm_record(type)) {
                auto f = fields[records[type-ARM_RECORD].first_field];
                array = (f.bits & ARM_ARRAY_FIELD) != 0;
                type = f.type;
            } else if (depth && p.kind[at-1] == TK_LBRACE) {
                // C also permits one pair of braces around a scalar.
                if (at+1 >= p.end || p.kind[at+1] == TK_LBRACE) return false;
            }
            ++depth;
            ++at;
        }
        if (!depth || at >= p.end || (p.kind[at] != TK_INT && p.kind[at] != PENDING_LITERAL) ||
            p.len[at] != 1 || p.src[p.off[at]] != '0') return false;
        ++at;
        while (depth--) {
            if (at < p.end && p.kind[at] == TK_COMMA) ++at;
            if (at >= p.end || p.kind[at++] != TK_RBRACE) return false;
        }
        p.pos = at;
        return true;
    }
    __attribute__((noinline)) bool local_attributes(ARM_THREAD uint32_t& align) {
        while (p.peek() == TK_ATTRIBUTE) {
            if (p.pos+3 < p.end && p.kind[p.pos+3] == TK_IDENT &&
                (arm_word(p.src+p.off[p.pos+3],p.len[p.pos+3],"aligned") ||
                 arm_word(p.src+p.off[p.pos+3],p.len[p.pos+3],"__aligned__"))) {
                ++p.pos;
                if (!p.take(TK_LPAREN) || !p.take(TK_LPAREN) || !p.take(TK_IDENT) || !p.take(TK_LPAREN))
                    return false;
                uint32_t n;
                if (!constant_argument(n,frame_limit) || !n || (n & (n-1)) || !p.take(TK_RPAREN) ||
                    !p.take(TK_RPAREN) || !p.take(TK_RPAREN)) return false;
                if (align < n) align = n;
            } else if (!p.parameter_attributes()) return false;
        }
        return true;
    }

    __attribute__((noinline)) bool declaration(uint32_t scope) {
        uint32_t align = 0;
        if (!local_attributes(align)) return false;
        while (p.peek() == TK_ALIGNAS) {
            while (binding < job->bindings && refs[binding].token < p.pos) ++binding;
            if (binding == job->bindings || refs[binding].token != p.pos ||
                refs[binding].index != ARM_EVAL) return false;
            auto ref = refs[binding++];
            if (align < ref.type) align = ref.type;
            p.pos = ref.upper;
        }
        if (!p.take(TK_REGISTER)) p.take(TK_AUTO);
        bool enum_body = false;
        if (p.peek() == TK_ENUM || p.peek() == TK_STRUCT || p.peek() == TK_UNION) {
            while (binding < job->bindings && refs[binding].token < p.pos) ++binding;
            if (binding < job->bindings && refs[binding].token == p.pos && refs[binding].index == ARM_EVAL) {
                enum_body = p.peek() == TK_ENUM;
                p.pos = refs[binding++].upper;
                if (p.peek() == TK_SEMI) return true;
                if (!enum_body) return false;
            }
        }
        if (p.take(TK_AUTO_TYPE)) {
            if (p.peek() != TK_IDENT) return false;
            auto slot = lookup(p.pos);
            if (slot != live && slot >= scope) return false;
            uint32_t id = p.pos++;
            if (!p.take(TK_ASSIGN) || !expression()) return false;
            uint32_t t = p.values[0].type;
            if (!bind(id,t,0)) return false;
            if (arm_record(t)) {
                if (!frame_address(17,locals[live-1].offset) || !copy_value(t,17,8)) return false;
            } else if (!memory(true,t,8,19,locals[live-1].offset)) return false;
            p.depth = 0;
            return true;
        }
        uint32_t spec = p.pos;
        uint32_t base;
        if (p.take(TK_TYPEOF)) {
            if (!p.take(TK_LPAREN)) return false;
            if (p.type_at(p.pos) && (p.peek() != TK_IDENT || lookup(p.pos) == live)) {
                base = arm_pointer(p,arm_specifier(p));
            } else {
                // Resolve the expression with the same name and member
                // lookup as normal, discarding its code and relocations.
                uint32_t code = p.used, calls = p.out->calls, before = live, saved_join = join;
                if (!expression(false,no_site,0,true)) return false;
                auto v = p.values[0];
                if ((v.type & ARM_ARRAY) || v.bits) return false;
                base = v.type & ARM_TYPE_MASK;
                p.used = code;
                p.out->calls = calls;
                live = before;
                join = saved_join;
                p.depth = 0;
            }
            if (!p.take(TK_RPAREN) || base == ARM_INVALID) return false;
        } else base = enum_body ? uint32_t(ARM_INT) : arm_specifier(p);
        if (arm_record(base) && p.take(TK_LBRACE)) {
            uint32_t braces = 1;
            while (braces && p.pos < p.end) {
                uint8_t k = p.kind[p.pos++];
                if (k == TK_LBRACE) ++braces;
                if (k == TK_RBRACE) --braces;
            }
            if (braces) return false;
            if (p.peek() == TK_SEMI) return true;
        }
        if (!local_attributes(align)) return false;
        do {
            uint32_t item_align = align;
            if (!local_attributes(item_align)) return false;
            uint32_t type = arm_pointer(p, base);
            uint32_t after = 0;
            bool grouped_array = false;
            if (p.peek() == TK_LPAREN) {
                auto nested = p.nested_type(p.pos,after);
                if (!p.take(TK_LPAREN)) return false;
                if (nested == ARM_INVALID) {
                    type = arm_pointer(p,type);
                    if (p.pos+1 >= p.end) return false;
                    if (p.kind[p.pos+1] == TK_LBRACK) grouped_array = true;
                    else if (p.kind[p.pos+1] == TK_RPAREN) after = p.pos+2;
                    else return false;
                } else {
                    type = nested;
                    if (!p.take(TK_STAR) || (p.take(TK_LPAREN) && !p.take(TK_STAR))) return false;
                    while (p.peek() == TK_STAR || arm_qualifier(p.peek())) ++p.pos;
                }
            }
            if (p.peek() != TK_IDENT || p.len[p.pos] > 128) return false;
            auto old = lookup(p.pos);
            if (old != live && old >= scope) return false;
            uint32_t id = p.pos++, slot = live, count = 0;
            if (after && p.peek() == TK_LBRACK) {
                while (binding < job->bindings && refs[binding].token < p.pos) ++binding;
                if (binding == job->bindings || refs[binding].token != p.pos ||
                    refs[binding].index != ARM_EVAL || refs[binding].upper != after) return false;
                count = refs[binding++].type;
                if (count == ARM_UNKNOWN_COUNT) {
                    if (after+1 >= p.end || p.kind[after] != TK_ASSIGN || p.kind[after+1] != TK_LBRACE)
                        return false;
                    count = initializer_count(after+2);
                    if (!count) return false;
                }
            }
            if (after) p.pos = after;
            if (variable_alias(type)) {
                auto element = fields[records[type-ARM_RECORD].first_field].type;
                if (p.depth || !load_bound(type,8) || stack[level-1].kind != TK_LBRACE) return false;
                p.values[p.depth++] = {8,ARM_ULONG};
                if (!variable_array(id,element,item_align,no_site,true)) return false;
                continue;
            }
            if (arm_record(type) && !records[type-ARM_RECORD].count && p.peek() != TK_LBRACK) {
                auto row = fields[records[type-ARM_RECORD].first_field];
                if (!row.bits) return false;
                count = row.bits & ~ARM_ARRAY_FIELD;
                type = row.type;
            } else if (p.take(TK_LBRACK)) {
                while (binding < job->bindings && refs[binding].token < p.pos-1) ++binding;
                if (binding < job->bindings && refs[binding].token == p.pos-1 &&
                    refs[binding].index == ARM_EVAL) {
                    auto bound = refs[binding++];
                    count = bound.type;
                    p.pos = bound.upper;
                } else if (p.pos+2 < p.end && p.peek() == TK_RBRACK && p.kind[p.pos+1] == TK_ASSIGN &&
                    arm_char_array(type) &&
                    (p.kind[p.pos+2] == TK_STR || (p.kind[p.pos+2] == TK_LBRACE &&
                     p.pos+3 < p.end && p.kind[p.pos+3] == TK_STR))) {
                    uint32_t literal = p.pos+2+uint32_t(p.kind[p.pos+2] == TK_LBRACE);
                    while (binding < job->bindings && refs[binding].token < literal) ++binding;
                    if (binding == job->bindings || refs[binding].token != literal) return false;
                    count = refs[binding].upper;
                } else if (p.peek() == TK_RBRACK) {
                    // Count top-level elements of an unsized initializer.
                    uint32_t past = p.pos+1;
                    while (binding < job->bindings && refs[binding].token < past) ++binding;
                    if (binding < job->bindings && refs[binding].token == past &&
                        refs[binding].index == ARM_ALIAS && arm_record(refs[binding].type))
                        past = refs[binding].upper;
                    if (past+1 >= p.end || p.kind[past] != TK_ASSIGN ||
                        p.kind[past+1] != TK_LBRACE) return false;
                    count = initializer_count(past+2);
                } else if ((p.peek() != TK_INT && p.peek() != PENDING_LITERAL) ||
                           p.pos+1 >= p.end || p.kind[p.pos+1] != TK_RBRACK) {
                    uint32_t start = p.used;
                    if (type == ARM_INVALID || type == ARM_VOID || !expression() ||
                        p.values[0].type >= ARM_VOID || p.peek() != TK_RBRACK) return false;
                    count = fixed_bound(start);
                    if (count == no_site) {
                        ++p.pos;
                        uint32_t bound = no_site;
                        if (p.peek() == TK_LBRACK) {
                            uint32_t after = 0;
                            uint32_t row = p.nested_type(p.pos,after);
                            if (!arm_record(row) || records[row-ARM_RECORD].count ||
                                fields[records[row-ARM_RECORD].first_field].type != type) return false;
                            bound = p.pos+1;
                            type = row;
                            p.pos = after;
                        }
                        if (stack[level-1].kind != TK_LBRACE || !local_attributes(item_align)) return false;
                        auto required = p.specified_align(spec,type);
                        if (required > item_align && required >= align_of(type)) item_align = required;
                        if (!variable_array(id,type,item_align,bound)) return false;
                        continue;
                    }
                    p.used = start;
                    p.depth = 0;
                } else {
                    uint32_t at = p.pos++;
                    auto n = arm_number(p.src+p.off[at], p.len[at]);
                    if (n.type == ARM_INVALID || n.value > frame_limit) return false;
                    count = uint32_t(n.value);
                }
                if (!count || !p.take(TK_RBRACK)) return false;
            }
            if (count && p.peek() == TK_LBRACK) {
                while (binding < job->bindings && refs[binding].token < p.pos) ++binding;
                if (binding == job->bindings || refs[binding].token != p.pos ||
                    refs[binding].index != ARM_ALIAS) return false;
                auto row = refs[binding++];
                uint32_t element = row.type;
                if (!arm_record(element)) return false;
                do {
                    ARM_DEVICE const auto& layout = records[element-ARM_RECORD];
                    if (layout.count || !(fields[layout.first_field].bits & ARM_ARRAY_FIELD)) return false;
                    element = fields[layout.first_field].type;
                } while (element != type && arm_record(element));
                if (element != type) return false;
                type = row.type;
                uint32_t bound = p.pos+1;
                p.pos = row.upper;
                if (variable_row(type)) {
                    if (grouped_array || stack[level-1].kind != TK_LBRACE ||
                        !local_attributes(item_align) || !p.immediate(count,ARM_ULONG) ||
                        !variable_array(id,type,item_align,bound)) return false;
                    continue;
                }
            }
            if ((grouped_array && !p.take(TK_RPAREN)) || !local_attributes(item_align)) return false;
            auto required = p.specified_align(spec,type);
            if (required > item_align && required >= align_of(type)) item_align = required;
            if (!bind(id,type,count,item_align)) return false;
            if (!item_align && required) locals[slot].alignment = required;
            if (p.take(TK_ASSIGN)) {
                uint32_t off = locals[slot].offset;
                bool rows = arm_record(type) && !records[type-ARM_RECORD].count;
                if (arm_record(type) && zero_initializer(type,count != 0)) {
                    if (!zero_frame(off,(extent()-off)/8)) return false;
                    continue;
                }
                if (integer128(value_type(type))) {
                    bool braces = p.take(TK_LBRACE);
                    if (count && !braces) return false;
                    uint32_t n = 0;
                    do {
                        if (n == (count ? count : 1) || !expression() || !coerce(0,value_type(type)) ||
                            !frame_address(17,off+n*16) || !copy_value(type,17,8)) return false;
                        p.depth = 0;
                        ++n;
                    } while (braces && p.take(TK_COMMA) && p.peek() != TK_RBRACE);
                    if (braces && !p.take(TK_RBRACE)) return false;
                    for (; n < count; ++n)
                        if (!memory(true,ARM_LONG,31,19,off+n*16) ||
                            !memory(true,ARM_LONG,31,19,off+n*16+8)) return false;
                    continue;
                }
                if (arm_record(type) && !rows) {
                    if (count) {
                        if (!p.take(TK_LBRACE)) return false;
                        if (!zero_frame(off,(extent()-off)/8)) return false;
                        uint32_t n = 0;
                        while (p.peek() != TK_RBRACE) {
                            if (!array_index(n,count)) return false;
                            uint32_t delta = n*size_of(type);
                            if (p.peek() == TK_LBRACE) {
                                if (!zero_initializer(type,false) && !expression(false,slot,delta)) return false;
                            } else if (!expression() || !coerce(0,type) || !frame_address(17,off+delta) ||
                                       !copy_value(type,17,8)) return false;
                            p.depth = 0;
                            ++n;
                            if (!p.take(TK_COMMA)) break;
                        }
                        if (!p.take(TK_RBRACE)) return false;
                        continue;
                    }
                    bool braces = p.peek() == TK_LBRACE;
                    if (!expression(false, braces ? slot : no_site) || !coerce(0, type)) return false;
                    if (!braces && (!frame_address(17, off) || !copy_value(type, 17, 8))) return false;
                    p.depth = 0;
                    continue;
                }
                bool wrapped = count && p.take(TK_LBRACE);
                if (count && ((!wrapped && p.peek() != TK_STR) ||
                              !zero_frame(off,(extent()-off)/8))) return false;
                if (rows) {
                    if (!wrapped || !row_initializer(slot)) return false;
                    continue;
                }
                if (count && arm_char_array(type) && p.peek() == TK_STR) {
                    if (!string_initializer(off,count,type)) return false;
                    if (wrapped) {
                        p.take(TK_COMMA);
                        if (!p.take(TK_RBRACE)) return false;
                    }
                    continue;
                }
                uint32_t i = 0;
                while (!count || p.peek() != TK_RBRACE) {
                    if ((count && !array_index(i,count)) || !expression() || !coerce(0, value_type(type)) ||
                        !memory(true, type, 8, 19, off + i*arm_size(type))) return false;
                    p.depth = 0;
                    ++i;
                    if (!count || !p.take(TK_COMMA)) break;
                }
                if (count && !p.take(TK_RBRACE)) return false;
            }
        } while (p.take(TK_COMMA));
        return true;
    }

    uint8_t compound(uint8_t op) const {
        switch (op) {
            case TK_MUL_ASSIGN: return TK_STAR;
            case TK_DIV_ASSIGN: return TK_SLASH;
            case TK_MOD_ASSIGN: return TK_PERCENT;
            case TK_ADD_ASSIGN: return TK_PLUS;
            case TK_SUB_ASSIGN: return TK_MINUS;
            case TK_SHL_ASSIGN: return TK_SHL;
            case TK_SHR_ASSIGN: return TK_SHR;
            case TK_AND_ASSIGN: return TK_AMP;
            case TK_XOR_ASSIGN: return TK_CARET;
            case TK_OR_ASSIGN: return TK_PIPE;
            default: return TK_EOF;
        }
    }
    bool update() {
        do {
            if (!expression(true)) return false;
            p.depth = 0;
        } while (p.take(TK_COMMA));
        return true;
    }
    bool truth(uint32_t i) {
        if (integer128(p.values[i].type) || complex_type(p.values[i].type)) return coerce(i,ARM_BOOL);
        return !arm_record(p.values[i].type) && (!arm_fp(p.values[i].type) || coerce(i, ARM_BOOL));
    }
    // File-private objects for block-scope statics are initialized once
    // by the object writer. Bind only their names in the current block.
    bool local_statics(uint32_t scope) {
        while (binding < job->bindings && refs[binding].token < p.pos) ++binding;
        if (binding == job->bindings) return false;
        uint32_t past = refs[binding].upper;
        if (past <= p.pos || past > p.end) return false;
        while (binding < job->bindings && refs[binding].token < past) {
            auto ref = refs[binding++];
            if (ref.index == ARM_LABEL) {
                has_label_values = true;
                continue;
            }
            auto old = lookup(ref.token);
            if (ref.upper != past || (old < live && old >= scope) || live == name_limit) return false;
            uint32_t next = extent();
            locals[live++] = Local{ref.token, static_storage, next, 0};
            remember(ref.token);
        }
        p.pos = past;
        return true;
    }

    // A direct jump can leave any number of VLA scopes, but it cannot
    // enter one. Restore SP from the first descriptor outside the target.
    __attribute__((noinline)) bool jump_to(uint32_t from, uint32_t to, uint32_t addr) {
        if (from != to) {
            uint32_t offset = 0;
            do {
                if (!from) return false;
                offset = p.words[from+1];
                from = p.words[from];
            } while (from != to);
            if (!memory(false, ARM_LONG, 16, 19, offset) || !p.emit(0x9100021fu)) return false;
        }
        return p.emit(branch(p.used, addr));
    }
    __attribute__((noinline)) uint32_t label_index(uint32_t id, uint32_t region = no_site) {
        uint32_t i = 0;
        while (i < nlabels && !p.same(labels[i].name,id)) ++i;
        if (i == nlabels) {
            if (nlabels == label_limit) return no_site;
            labels[nlabels++] = Label{id,no_site,0,region};
        } else if (labels[i].region != region) return no_site;
        return i;
    }
    bool label(bool jump, uint32_t region = no_site) {
        if (p.peek() != TK_IDENT) return false;
        uint32_t id = p.pos++;
        if (!p.take(jump ? TK_SEMI : TK_COLON)) return false;
        if (jump) falls = false;
        return label_edge(id,jump,region);
    }
    // Direct goto and asm goto share VLA scope checks and forward chains.
    // Reserve space for a large frame offset, load, SP restore and branch
    // when a forward jump originates inside a VLA scope.
    __attribute__((noinline)) bool label_edge(uint32_t id, bool jump, uint32_t region = no_site) {
#ifdef GPUCC_METAL_SHADER
        if (arm_parallel && recording) {
            if (region != no_site) return false; // let the owner verify the whole expression
            if (!jump) { ++entries; falls = true; }
            return block_edge(id,jump ? TK_GOTO : TK_IDENT);
        }
#endif
        uint32_t i = label_index(id,region);
        if (i == no_site) return false;
        uint32_t scope = array_scope();
        constexpr uint32_t extended = 0x80000000u;
        if (jump) {
            if (labels[i].addr != no_site) return jump_to(scope,labels[i].chain,labels[i].addr);
            if (!p.emit(labels[i].chain)) return false;
            labels[i].chain = p.used;
            if (scope) {
                labels[i].chain |= extended;
                if (!p.emit(scope) || !p.emit(0) || !p.emit(0) || !p.emit(0)) return false;
            }
        } else {
            if (labels[i].addr != no_site) return false;
            if (region == no_site) ++entries;
            uint32_t end = p.used, head = labels[i].chain;
            while (head) {
                bool large = head & extended;
                p.used = (head & ~extended)-1;
                head = p.words[p.used];
                uint32_t source = large ? p.words[p.used+1] : 0;
                uint32_t limit = p.used + (large ? 5u : 1u);
                if (!jump_to(source,scope,end) || p.used > limit) return false;
                while (p.used < limit) if (!p.emit(0xd503201fu)) return false;
            }
            p.used = labels[i].addr = end;
            labels[i].chain = scope;
            falls = true;
        }
        return true;
    }

    // GNU labels-as-values refer to the containing function. Record
    // instruction offsets after forward and backward labels are resolved.
    __attribute__((noinline)) bool label_values() {
        for (uint32_t k = 0; k < job->bindings; ++k) {
            auto ref = refs[k];
            if (ref.index != ARM_LABEL) continue;
            uint32_t n = 0;
            while (n < nlabels && !p.same(ref.token,labels[n].name)) ++n;
            if (n == nlabels || labels[n].region != no_site || p.out->calls >= site_capacity) return false;
            sites[p.out->calls++] = {labels[n].addr | ARM_LABEL_SITE,ref.token};
        }
        return true;
    }

    __attribute__((noinline)) bool selection() {
        if (!push(TK_SWITCH) || !p.take(TK_LPAREN) || !expression() ||
            !p.take(TK_RPAREN) || (p.peek() != TK_LBRACE && p.peek() != TK_DO &&
            p.peek() != TK_CASE && p.peek() != TK_DEFAULT)) return false;
        uint32_t t = arm_promote(p.values[0].type);
        if (arm_fp(t) || t >= ARM_PTR) return false;
        stack[level-1].start = p.used;
        stack[level-1].continues = t;
        stack[level-1].first_case = ncases;
        stack[level-1].first_range = ranges;
        p.depth = 0;
        falls = false;
        return p.emit(0);
    }

    // Keep the selector above any surrounding expression. Fallthrough takes
    // an unconditional branch over the next comparison, so the case body
    // may reuse that register. Default can appear anywhere in the block.
    __attribute__((noinline)) bool case_label(bool other, uint32_t base = 0, uint32_t floor = 0) {
        if (!floor) ++entries;
        uint32_t parent = level;
        while (parent > floor && stack[parent-1].kind != TK_SWITCH) --parent;
        if (parent == floor) return false;
        ARM_DEVICE auto& c = stack[parent-1];
        if (array_scope(c.scope)) return false;
        if (other) {
            if (c.exit != no_site) return false;
            c.exit = p.used;
        } else {
            uint32_t key = p.pos-1;
            while (binding < job->bindings && refs[binding].token < key) ++binding;
            uint64_t value, last;
            if (binding < job->bindings && refs[binding].token == key && refs[binding].index == ARM_CASE) {
                auto lo = refs[binding++];
                if (binding == job->bindings || refs[binding].index != ARM_CASE) return false;
                auto hi = refs[binding++];
                value = (uint64_t(lo.upper) << 32) | lo.type;
                last = (uint64_t(hi.upper) << 32) | hi.type;
                p.pos = hi.token;
            } else if (p.peek() == TK_IDENT) {
                while (binding < job->bindings && refs[binding].token < p.pos) ++binding;
                if (binding == job->bindings || refs[binding].token != p.pos ||
                    refs[binding].index != ARM_ENUM) return false;
                auto item = refs[binding++];
                value = item.upper;
                if (item.type == ARM_INT && value > 0x7fffffffu) value -= 0x100000000ull;
                last = value;
                ++p.pos;
            } else {
                if (p.peek() != TK_INT && p.peek() != TK_CHAR && p.peek() != PENDING_LITERAL) return false;
                auto number = arm_number(p.src+p.off[p.pos], p.len[p.pos],p.plain_char);
                if (number.type == ARM_INVALID) return false;
                value = last = number.value;
                ++p.pos;
            }

            // Convert endpoints to the promoted selector type before checking
            // ordering and overlap. Flip the sign bit to use unsigned order.
            bool wide = arm_wide(c.continues);
            if (!wide) {
                value = uint32_t(value);
                last = uint32_t(last);
            }
            uint64_t bias = (c.continues & 1) ? 0 : uint64_t(1) << (wide ? 63 : 31);
            uint64_t low = value ^ bias, high = last ^ bias;
            if (high < low || ncases == ranges) return false;
            // Grow individual cases from one end, pairs from the other.
            // No extra per-lane storage is needed for the ordinary case.
            for (uint32_t i = c.first_case; i < ncases; ++i)
                if (cases[i]-low <= high-low) return false;
            for (uint32_t i = ranges; i < c.first_range; i += 2)
                if (high >= cases[i] && low <= cases[i+1]) return false;
            if (low == high) cases[ncases++] = low;
            else {
                if (ranges-ncases < 2) return false;
                cases[--ranges] = high;
                cases[--ranges] = low;
            }

            uint32_t skip = p.used;
            if (!p.emit(0)) return false;
            p.words[c.start] = branch(c.start, p.used);
            uint32_t sf = wide ? 0x80000000u : 0;
            uint32_t reg = base+9, selector = base+8;
            if (!p.immediate_reg(value,c.continues,reg)) return false;
            if (low != high) {
                // Unsigned (selector - value) <= span works across zero
                // and at both integer limits, without changing the selector.
                if (!p.emit(sf | 0x4b000000u | (reg << 16) | (selector << 5) | reg) ||
                    !p.immediate_reg(high-low,c.continues,17)) return false;
                selector = reg;
                reg = 17;
            }
            if (!p.emit(sf | 0x6b00001fu | (reg << 16) | (selector << 5)) ||
                !p.emit(low == high ? 0x54000040u : 0x54000049u)) return false;
            c.start = p.used;
            if (!p.emit(0)) return false;
            p.words[skip] = branch(skip, p.used);
        }
        falls = c.entry;
        return p.take(TK_COLON);
    }

    bool type_start() const {
        return p.peek() == TK_ALIGNAS || p.peek() == TK_AUTO_TYPE || p.peek() == TK_TYPEOF ||
               p.peek() == TK_REGISTER || p.peek() == TK_AUTO ||
               (p.type_at(p.pos) && (p.peek() != TK_IDENT || lookup(p.pos) == live));
    }
    bool push(uint32_t k) {
        if (level == level_limit) return false;
        stack[level++] = Control{k, live, p.used, no_site, 0, 0, falls, 0, no_site};
        return true;
    }
    // A trailing cset w8,cc follows a comparison. Branch on its flags
    // directly. The encoded CSINC condition is the inverse of cc.
    uint32_t condition(bool nonzero) {
        auto word = p.instruction(p.used-1);
        // A ternary branch may already target the next instruction.
        // Removing cset there would skip this test for its true arm.
        if (p.used != join && (word & 0xffff0fffu) == 0x1a9f07e8u) {
            --p.used;
            return 0x54000000u | (((word >> 12) & 15u) ^ uint32_t(nonzero));
        }
        return (arm_wide(p.values[0].type) ? 0x80000000u : 0u) | (nonzero ? 0x35000008u : 0x34000008u);
    }
    bool test_value(uint32_t end_token) {
        do {
            if (!expression(true)) return false;
            if (p.peek() == TK_COMMA) p.depth = 0;
        } while (p.take(TK_COMMA));
        if (p.values[0].type == ARM_VOID || !truth(0) || !p.take(end_token)) return false;
        p.depth = 0;
        return true;
    }
    bool test(uint32_t end_token) {
        if (!test_value(end_token)) return false;
        if (stack[level-1].kind == TK_IF || stack[level-1].kind == TK_WHILE ||
            stack[level-1].kind == TK_FOR) {
            stack[level-1].known = known_truth(0);
            stack[level-1].fixups = p.out->calls;
            stack[level-1].entries = entries;
        }
        uint32_t word = condition(false);
        stack[level-1].exit = p.used;
        return p.emit(word);
    }
    bool loop_for() {
        if (!push(TK_FOR) || !p.take(TK_LPAREN)) return false;
        if (p.peek() != TK_SEMI && !(type_start() ? declaration(live) : update())) return false;
        if (!p.take(TK_SEMI)) return false;
        uint32_t cond = p.used;
        if (!p.take(TK_SEMI) && !test(TK_SEMI)) return false;
        // Lay out the update before the body, keeping the token cursor
        // monotonic. The first iteration jumps past the update.
        uint32_t skip = p.used;
        if (!p.emit(0)) return false;
        stack[level-1].start = p.used;
        if (!p.take(TK_RPAREN) && (!update() || !p.take(TK_RPAREN))) return false;
        if (!p.emit(branch(p.used, cond))) return false;
        p.words[skip] = branch(skip, p.used);
        return true;
    }
    bool transfer(bool stop) {
        return p.take(TK_SEMI) && transfer_edge(stop);
    }
    bool transfer_edge(bool stop) {
        for (uint32_t i = level; i; --i) {
            auto c = stack[i-1];
            if (c.kind != TK_FOR && c.kind != TK_WHILE && c.kind != TK_DO &&
                !(stop && c.kind == TK_SWITCH)) continue;
            // Store an index+1 linked list in the as-yet unpatched words.
            if (!restore_arrays(c.scope) || !p.emit(stop ? c.breaks : c.continues)) return false;
            if (stop) stack[i-1].breaks = p.used;
            else stack[i-1].continues = p.used;
            falls = false;
            return true;
        }
#ifdef GPUCC_METAL_SHADER
        if (arm_parallel && recording) {
            falls = false;
            return block_edge(0,stop ? TK_BREAK : TK_CONTINUE);
        }
#endif
        return false;
    }
    void patch_chain(uint32_t head, uint32_t to) {
        while (head) {
            uint32_t at = head-1;
            head = p.words[at];
            p.words[at] = branch(at, to);
        }
    }

    // Complete one statement, unwinding any unbraced parents. An else
    // binds to the innermost pending if. Only a block can accept a list.
    bool complete() {
        while (level && stack[level-1].kind != TK_LBRACE) {
            auto c = stack[--level];
            live = c.scope;
            if (c.kind == TK_IF) {
                if (c.known == 0 && c.entries == entries) drop_fixups(c.fixups);
                if (p.take(TK_ELSE)) {
                    uint32_t jump = falls ? p.used : no_site;
                    if (falls && !p.emit(0)) return false;
                    patch_test(c.exit);
                    // An else-if chain needs one pending list of exits.
                    // No braces or other statements can intervene here.
                    if (level && stack[level-1].kind == TK_ELSE && stack[level-1].known != 1 &&
                        c.known != 1) {
                        ARM_DEVICE auto& parent = stack[level-1];
                        if (jump != no_site) { p.words[jump] = parent.breaks; parent.breaks = jump+1; }
                        parent.entry = parent.entry || falls;
                        falls = c.entry;
                        return true;
                    }
                    if (!push(TK_ELSE)) return false;
                    stack[level-1].exit = jump;
                    stack[level-1].known = c.known;
                    stack[level-1].entries = entries;
                    stack[level-1].fixups = p.out->calls;
                    falls = c.entry;
                    return true;
                }
                patch_test(c.exit);
                if (c.known != 1) falls = c.entry;
            } else if (c.kind == TK_ELSE) {
                if (c.known == 1 && c.entries == entries) drop_fixups(c.fixups);
                patch_chain(c.breaks,p.used);
                if (c.exit != no_site) p.words[c.exit] = branch(c.exit, p.used);
                falls = falls || c.entry;
            } else if (c.kind == TK_SWITCH) {
                p.words[c.start] = branch(c.start, c.exit == no_site ? p.used : c.exit);
                patch_chain(c.breaks, p.used);
                falls = c.entry && (falls || c.exit == no_site || c.breaks);
                ncases = c.first_case;
                ranges = c.first_range;
            } else {
                if (c.kind == TK_DO) {
                    patch_chain(c.continues, p.used);
                    if (!p.take(TK_WHILE) || !p.take(TK_LPAREN) ||
                        !test_value(TK_RPAREN) || !p.take(TK_SEMI)) return false;
                    c.known = known_truth(0);
                    uint32_t word = condition(true);
                    if (!p.emit(word | (((c.start-p.used) & 0x7ffffu) << 5))) return false;
                } else {
                    patch_chain(c.continues, c.start);
                    if (!p.emit(branch(p.used, c.start))) return false;
                    if (c.exit != no_site) patch_test(c.exit);
                }
                patch_chain(c.breaks, p.used);
                // A do loop can reach its condition only from a live tail or a continue.
                bool tested = c.kind != TK_DO || falls || c.continues;
                bool can_exit = c.known != 1 && (c.kind != TK_FOR || c.exit != no_site);
                falls = c.entry && (c.breaks || (tested && can_exit));
            }
        }
        return true;
    }

    bool epilogue() {
#ifdef GPUCC_METAL_SHADER
        return p.emit(arm_op(AI_FREE)) && p.emit(arm_op(AI_POP_BASE)) &&
               p.emit(arm_op(AI_RESTORE)) && p.emit(arm_op(AI_RET));
#else
        return p.emit(0xd10043bfu) && p.emit(0xf84107f3u) &&
               p.emit(0xa8c17bfdu) && p.emit(0xd65f03c0u);
#endif
    }
#ifdef GPUCC_METAL_SHADER
    #include "arm64_blocks.hpp"
#endif
    bool parse() {
        bool verify_gaps = true;
#ifdef GPUCC_METAL_SHADER
        binding = 0;
        p.cursor = &binding;
        verify_gaps = false;
        if (!arm_parallel || !block_job) {
            // The CPU reference checks these gaps inline in signature().
            uint first = job->range.first+1, last = job->range.end-1;
            for (uint i = first >> 5; i <= (last >> 5); ++i) {
                uint mask = gaps[i];
                if (i == (first >> 5)) mask &= ~0u << (first & 31);
                if (i == (last >> 5)) mask &= ~0u >> (31 - (last & 31));
                if (mask) {
                    p.pos = (i << 5) + ctz(mask);
                    p.end = job->range.end;
                    return false;
                }
            }
        }
#endif
        if (!p.signature(job->range, ARM_BODY_TOKENS, verify_gaps)) return false;
        frame_align = 16;
        level = high = vector_end = target = staged = binding = join = entries = 0;
        live = ncases = nlabels = 0;
        ranges = case_limit;
        falls = true;
        has_vla = has_label_values = indirect_jump = false;
#ifdef GPUCC_METAL_SHADER
        if (!p.emit(arm_op(AI_SAVE)) || !p.emit(arm_op(AI_FRAME)) || !p.emit(arm_op(AI_PUSH_BASE)) ||
            !p.emit(arm_const(true,19,0)) || !p.emit(arm_op(AI_ALLOC)) || !p.emit(arm_op(AI_BASE))) return false;
#else
        if (!p.emit(0xa9bf7bfdu) || !p.emit(0x910003fdu) || !p.emit(0xf81f0ff3u) ||
            !p.emit(0xd2800013u) || !p.emit(0xcb3363ffu) || !p.emit(0x910003f3u)) return false;
#endif
        // The hidden result pointer occupies a slot even with no locals.
        // A zero-sized frame here would overwrite the caller's saved x19.
        if (by_address(p.proto.result)) {
            high = 8;
            if (!memory(true, ARM_LONG, 8, 19)) return false;
        }
        Placement incoming{0,0,0,job->linux_abi != 0};
        for (uint32_t i = 0; i < p.nargs; ++i) {
            auto t = p.proto.args[i];
            if (arm_record(t)) {
                if (!bind(p.args[i], t, 0) || !frame_address(17, locals[i].offset) ||
                    !transfer_record(t, 17, incoming, true)) return false;
                continue;
            }
            uint32_t passed = p.old_style ? arm_default_argument(t) : t;
            uint32_t loc = incoming.next(passed);
            uint32_t reg = loc < 8 && !arm_fp(passed) ? loc : 16u;
            if (loc >= 8) {
                if (!memory(false, passed, 16, 29, 16 + loc-8)) return false;
            } else if (arm_fp(passed) && !p.from_fp(passed, loc, 16)) return false;
            if (passed != t) {
                p.values[0] = {reg,passed};
                if (!p.convert(0,t)) return false;
            }
            if (!bind(p.args[i], t, 0) || !memory(true, t, reg, 19, locals[i].offset)) return false;
        }
        // Capture adjusted matrix parameter strides after saving every
        // incoming register. Scratch slots follow the ordinary parameters.
        for (uint32_t i = 0; i < p.nargs; ++i) {
            auto t = p.proto.args[i];
            if (t < ARM_RECORD+ARM_RECORD_LIMIT || !variable_row(arm_pointee(t))) continue;
            auto pos = p.pos;
            p.pos = p.args[i]+1;
            if (!p.take(TK_LBRACK) || !p.parameter_bound() || !p.take(TK_LBRACK) ||
                !bind(no_site,ARM_ULONG,0)) return false;
            uint32_t offset = locals[live-1].offset;
            if (!save_stride(arm_pointee(t),p.pos,offset,i)) return false;
            locals[i].type |= matrix_parameter;
            locals[i].count = offset;
            p.pos = pos;
        }
        if (!push(TK_LBRACE)) return false;
        stack[0].scope = 0; // parameters share the outermost scope
        while (level && p.pos < p.end) {
#ifdef GPUCC_METAL_SHADER
            if (arm_parallel && block_job && !recording && p.pos >= block_job->anchor) {
                if (p.pos != block_job->anchor || !begin_block()) return false;
                if (block_job->mode == ARM_EXPRESSION) return expression_block() && end_block();
            } else if (arm_parallel && remaining && p.pos >= next_block->first) {
                if (next_block->mode == ARM_EXPRESSION && next_block->first == next_block->anchor &&
                    !expression_ready()) {
                    remaining = 0;
                    continue;
                }
                bool used = p.pos == next_block->first && can_merge();
                if (used) {
                    if (next_block->span && next_block->span <= p.capacity-p.used) {
                        // This group needs no external fixups. Reserve
                        // space now and let the final dispatch copy it.
                        device ArmBlock& last = next_block[31];
                        next_block->destination = p.used;
                        p.used += next_block->span;
                        p.pos = last.end;
                        target = last.target;
                        binding = last.binding;
                        if (high < next_block->frame) high = next_block->frame;
                        if (frame_align < next_block->alignment) frame_align = next_block->alignment;
                        if (last.flags & 4) join = p.used;
                        next_block += 31;
                        remaining -= 31;
                    } else if (!merge_block()) return false;
                }
                ++next_block;
                --remaining;
                if (used) {
                    if (!complete()) return false;
                    continue;
                }
            }
#endif
            uint8_t k = p.peek();
            if (k == TK_IDENT && p.pos+1 < p.end && p.kind[p.pos+1] == TK_COLON) {
                if (!label(false)) return false;
                continue;
            }
            if (p.take(TK_SWITCH)) {
                if (!selection()) return false;
                continue;
            }
            if (p.take(TK_CASE) || p.take(TK_DEFAULT)) {
                if (!case_label(k == TK_DEFAULT)) return false;
                continue;
            }
            if (p.take(TK_LBRACE) || p.take(TK_DO)) {
                if (!push(k)) return false;
                continue;
            }
            if (p.take(TK_IF) || p.take(TK_WHILE)) {
                if (!push(k) || !p.take(TK_LPAREN) || !test(TK_RPAREN)) return false;
                continue;
            }
            if (p.take(TK_FOR)) {
                if (!loop_for()) return false;
                continue;
            }
            while (binding < job->bindings && refs[binding].token < p.pos) ++binding;
            if (binding < job->bindings && refs[binding].token == p.pos && refs[binding].index == ARM_EVAL &&
                refs[binding].type == ARM_INVALID) {
                if (stack[level-1].kind != TK_LBRACE) return false;
                p.pos = refs[binding++].upper;
                if (!p.take(TK_SEMI)) return false;
            } else if (p.take(TK_RBRACE)) {
                if (stack[level-1].kind != TK_LBRACE) return false;
                if (falls && !restore_arrays(stack[level-1].scope)) return false;
                live = stack[--level].scope;
            } else if (p.take(TK_RETURN)) {
                if (p.proto.result != ARM_VOID &&
                    (!expression() || !return_value())) return false;
                if (!p.take(TK_SEMI) || !epilogue()) return false;
                p.depth = 0;
                falls = false;
            } else if (k == TK_ATTRIBUTE && p.pos+3 < p.end &&
                       (arm_word(p.src+p.off[p.pos+3],p.len[p.pos+3],"aligned") ||
                        arm_word(p.src+p.off[p.pos+3],p.len[p.pos+3],"__aligned__"))) {
                if (!declaration(stack[level-1].scope) || !p.take(TK_SEMI)) return false;
            } else if (k == TK_ATTRIBUTE && p.pos+3 < p.end && (p.len[p.pos+3] == 6 || p.len[p.pos+3] == 10)) {
                if (!p.parameter_attributes()) return false;
                if (p.peek() == TK_STATIC) continue;
                if (!declaration(live) || !p.take(TK_SEMI)) return false;
            } else if (k == TK_ATTRIBUTE || k == TK_TYPEDEF || k == TK_STATIC_ASSERT) {
                while (binding < job->bindings && refs[binding].token < p.pos) ++binding;
                if (binding == job->bindings || refs[binding].token != p.pos ||
                    refs[binding].index != ARM_EVAL) return false;
                auto decl = refs[binding++];
                p.pos = decl.upper;
                if (k == TK_TYPEDEF) {
                    for (uint32_t i = 0; i < decl.type; ++i) {
                        if (binding == job->bindings) return false;
                        auto item = refs[binding++];
                        if (item.index != ARM_EVAL || item.upper > p.pos || !variable_alias(item.type) ||
                            !bind(no_site,saved_bound | item.type,0) ||
                            !save_stride(item.type,item.token,locals[live-1].offset,live-1)) return false;
                    }
                }
                if (!p.take(TK_SEMI)) return false;
            } else if (p.take(TK_BUILTIN_TRAP) || p.take(TK_BUILTIN_UNREACHABLE)) {
                if (!p.take(TK_LPAREN) || !p.take(TK_RPAREN) || !p.take(TK_SEMI) ||
                    !p.emit(0xd4200020u)) return false; // brk #1
                falls = false;
            } else if (p.take(TK_ASM)) {
                if (!assembly() || !p.take(TK_SEMI)) return false;
            } else if (p.take(TK_GOTO)) {
                if (p.take(TK_STAR)) {
                    indirect_jump = true;
                    if (!expression() || p.values[0].type != ARM_PTR+ARM_VOID ||
                        !p.take(TK_SEMI) || !p.emit(0xd61f0100u)) return false; // br x8
                    p.depth = 0;
                    falls = false;
                } else if (!label(true)) return false;
            } else if (p.pos+1 < p.end && p.kind[p.pos+1] == TK_STATIC && arm_type_start(k)) {
                p.pos += 2;
                if (stack[level-1].kind != TK_LBRACE || !local_statics(stack[level-1].scope)) return false;
            } else if (p.take(TK_STATIC) || p.take(TK_THREAD) || p.take(TK_EXTERN)) {
                if (k == TK_THREAD) {
                    if (!p.take(TK_STATIC)) return false;
                } else p.take(TK_THREAD);
                if (stack[level-1].kind != TK_LBRACE || !local_statics(stack[level-1].scope)) return false;
            } else if (p.take(TK_BREAK) || p.take(TK_CONTINUE)) {
                if (!transfer(k == TK_BREAK)) return false;
            } else if (type_start()) {
                if (stack[level-1].kind != TK_LBRACE || !declaration(stack[level-1].scope) ||
                    !p.take(TK_SEMI)) return false;
            } else if (!p.take(TK_SEMI) && (!update() || !p.take(TK_SEMI))) return false;
            if (!complete()) return false;
        }
#ifdef GPUCC_METAL_SHADER
        if (arm_parallel && block_job) return end_block();
#endif
        // Keep SP 16-byte aligned at every call.
        for (uint32_t i = 0; i < nlabels; ++i) if (labels[i].addr == no_site) return false;
        if (has_label_values && !label_values()) return false;
        if (high > frame_limit || staged || (has_vla && (indirect_jump || has_label_values))) return false;
        if (falls) {
            // Only main has a defined implicit result. Other functions may
            // fall off the end when the caller discards the return value.
            if (p.proto.result == ARM_INT && arm_word(p.src+p.off[p.name],p.len[p.name],"main") &&
                !p.emit(0x52800000u)) return false;
            if (!epilogue()) return false;
        }
        uint32_t frame = (high+15) & ~15u;
        if (frame_align > 16) {
            // FP still addresses incoming stack arguments and restores
            // the entry SP. Skip the ordinary fixed-size prologue.
            p.words[3] = branch(3,p.used);
            if (!p.emit(0xd2800013u | ((frame & 65535) << 5)) ||
                (frame >= 65536 && !p.emit(0xf2a00013u | ((frame >> 16) << 5))) ||
                !p.emit(0xcb3363f3u) || !align_stack(19,frame_align,frame+frame_align > 16384) ||
                !p.emit(branch(p.used,6))) return false;
        } else if (frame <= 16384) p.words[3] |= frame << 5;
        else {
            // Touch each intervening 16 KiB Darwin stack page. Keep the
            // ordinary prologue and every body branch at its original site.
            p.words[3] = branch(3,p.used);
            uint32_t pages = (frame-1) >> 14;
            frame -= pages << 14;
            // x19 is saved and will become the base after the last step.
            if (!p.emit(0xd2800013u | (pages << 5)) ||
                !p.emit(0xd14013ffu) || !p.emit(0xf90003ffu) || // sub sp, sp, #16384; str xzr, [sp]
                !p.emit(0xf1000673u) || !p.emit(0x54ffffa1u) || // subs x19, x19, #1; b.ne -12
                !p.emit(0xd2800013u | (frame << 5)) || !p.emit(branch(p.used,4))) return false;
        }
        return !level && p.pos == p.end && target == job->targets;
    }
    void compile() {
        p.out->indexed = p.out->confirmed = 0;
        p.out->count = p.out->calls = 0;
        if (parse()) p.out->count = p.used;
        else p.out->name = p.pos < p.end ? p.pos : p.end-1;
    }
};

#ifdef GPUCC_METAL_SHADER
// Independent type-name candidates for casts, declarations, sizeof and
// signatures. Reuse the scalar grammar with the job's lexical bindings.
// The consuming parser still decides whether a name denotes a local or
// a type. Zero is a miss, all ones requests ordinary parsing.
kernel void arm_type_names(device const char* src [[buffer(0)]],
                           device const uchar* kind [[buffer(1)]],
                           device const uint* off [[buffer(2)]],
                           device const uint* len [[buffer(3)]],
                           device const ArmFlowJob* jobs [[buffer(4)]],
                           device const ArmBinding* refs [[buffer(5)]],
                           device ArmTypeTile* tiles [[buffer(6)]],
                           device uint* names [[buffer(7)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]]) {
    device const ArmFlowJob& job = jobs[tiles[group].owner];
    uint i = tiles[group].first+lane;
    uint entry = 0;
    if (i < job.range.end) {
        if (kind[i] == TK_IDENT || arm_type_start(kind[i])) {
            ArmEmitter<ArmFlowCode> p{src,kind,off,len,nullptr};
            p.plain_char = job.plain_char;
            p.bindings = refs+job.first_ref;
            p.binding_count = job.bindings;
            p.pos = i;
            p.end = job.range.end;
            uint alias = kind[i] == TK_IDENT ? p.alias_type(i) : 0u;
            if (alias != ARM_INVALID) {
                uint t = arm_specifier(p);
                uint width = p.pos-i;
                entry = t < ARM_INVALID && width && width < 65536 &&
                        (kind[i] != TK_IDENT || alias == t) ? (width << 16) | t : ~0u;
            }
        }
        names[i] = entry;
    }
    threadgroup uint counts[8];
    uint n = simd_sum(uint(entry && entry != ~0u));
    if (!(lane & 31)) counts[lane >> 5] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) {
        uint sum = 0;
        for (uint j = 0; j < 8; ++j) sum += counts[j];
        tiles[group].count = sum;
    }
}

#include "arm64_tree.metal"

// Adjacent closed lists with no outgoing edges, data or call fixups
// have additive lengths. One SIMD group computes their disjoint output
// ranges. Unaligned tails and failed speculation use ordinary merging.
kernel void arm_pack_statements(device ArmBlock* blocks [[buffer(0)]],
                               device const ArmFlowJob* jobs [[buffer(1)]],
                               uint i [[thread_position_in_grid]]) {
    uint first = i & ~31u;
    device ArmBlock& b = blocks[i];
    device const ArmFlowJob& job = jobs[b.owner];
    bool ok = b.mode && b.mode != ARM_TREE && b.output.count > 1 && !b.output.calls &&
              !b.events && !b.entries && (b.flags & 3) == 1 && b.locals == blocks[first].locals &&
              b.owner == blocks[first].owner && first >= job.first_block &&
              first+32 <= job.first_block+job.blocks &&
              (i == first || b.first == blocks[i-1].end);
    if (!simd_all(ok)) return;
    uint length = b.output.count-1;
    b.offset = simd_prefix_exclusive_sum(length);
    uint size = simd_sum(length);
    uint frame = simd_max(b.frame);
    uint align = simd_max(b.alignment);
    if (i == first) {
        b.span = size;
        b.frame = frame;
        b.alignment = align;
    }
}

kernel void arm_copy_statements(device ArmBlock* blocks [[buffer(0)]],
                               device const ArmFlowJob* jobs [[buffer(1)]],
                               device uint* words [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
    uint dest = blocks[i & ~31u].destination;
    if (!dest) return;
    device ArmBlock& b = blocks[i];
    device uint* out = words+jobs[b.owner].first_word;
    for (uint k = 0; k < b.output.count-1; ++k) out[dest+b.offset+k] = out[b.word+1+k];
    b.consumed = 1;
}

kernel void arm_flow(device const char* src [[buffer(0)]],
                     device const uchar* kind [[buffer(1)]],
                     device const uint* off [[buffer(2)]],
                     device const uint* len [[buffer(3)]],
                     device const ArmFlowJob* jobs [[buffer(4)]],
                     device ArmFlowCode* output [[buffer(5)]],
                     device const ArmPrototype* signatures [[buffer(6)]],
                     device const ArmBinding* refs [[buffer(7)]],
                     device ArmCall* sites [[buffer(8)]],
                     device uint* words [[buffer(9)]],
                     device const ArmRecord* records [[buffer(10)]],
                     device const ArmField* fields [[buffer(11)]],
                     device const uint* gaps [[buffer(14)]],
                     device const ulong* hashes [[buffer(15)]],
                     device const uint* specifiers [[buffer(16)]],
                     constant uint& width [[buffer(17)]],
                     device uint* arena [[buffer(18)]],
                     device const uint* offsets [[buffer(19)]],
                     constant uint& base [[buffer(20)]],
                     device const ArmSyntax* syntax [[buffer(21)]],
                     constant uint& indexed [[buffer(22)]],
                     uint tid [[thread_position_in_grid]]) {
    if ((tid & 31) >= width) return;
    uint slot = (tid >> 5)*width + (tid & 31);
    uint i = base+slot;
    ArmFlowParser<false> parser{src, kind, off, len, jobs+i, output+i, signatures, refs, sites, words, records, fields};
    if (indexed) parser.syntax = syntax;
    parser.attach(arena+offsets[slot]);
    parser.gaps = gaps;
    parser.hashes = hashes;
    if (arm_parallel_types(parser.job->range)) parser.p.specifiers = specifiers;
    parser.compile();
}

kernel void arm_block_flow(device const char* src [[buffer(0)]],
                     device const uchar* kind [[buffer(1)]],
                     device const uint* off [[buffer(2)]],
                     device const uint* len [[buffer(3)]],
                     device const ArmFlowJob* jobs [[buffer(4)]],
                     device ArmFlowCode* output [[buffer(5)]],
                     device const ArmPrototype* signatures [[buffer(6)]],
                     device const ArmBinding* refs [[buffer(7)]],
                     device ArmCall* sites [[buffer(8)]],
                     device uint* words [[buffer(9)]],
                     device const ArmRecord* records [[buffer(10)]],
                     device const ArmField* fields [[buffer(11)]],
                     device ArmBlock* blocks [[buffer(12)]],
                     constant uint& phase [[buffer(13)]],
                     device const uint* gaps [[buffer(14)]],
                     device const ulong* hashes [[buffer(15)]],
                     device const uint* specifiers [[buffer(16)]],
                     constant uint& width [[buffer(17)]],
                     device uint* arena [[buffer(18)]],
                     device const uint* offsets [[buffer(19)]],
                     constant uint& base [[buffer(20)]],
                     device const ArmSyntax* syntax [[buffer(21)]],
                     constant uint& indexed [[buffer(22)]],
                     uint tid [[thread_position_in_grid]]) {
    if ((tid & 31) >= width) return;
    uint slot = (tid >> 5)*width + (tid & 31);
    uint i = base+slot;
    bool worker = i < phase;
    device ArmBlock* part = worker ? blocks+i : nullptr;
    uint owner = worker ? part->owner : i-phase;
    if (!worker && bool(jobs[owner].blocks) == bool(phase)) return;
    device const ArmFlowJob* job = jobs+owner;
    device ArmFlowCode* dest = worker ? &part->output : output+owner;
    ArmFlowParser<true> parser{src, kind, off, len, job, dest, signatures, refs, sites, words, records, fields};
    if (worker) {
        parser.p.words += part->word;
        parser.p.capacity = part->capacity;
        parser.sites += part->site;
        parser.site_capacity = part->site_capacity;
    }
    if (job->blocks) {
        device ArmBlock* interval = worker ? part : blocks+job->first_block;
        if (interval->mode == ARM_TREE) {
            parser.tree_job = interval;
            parser.tree_start = interval->first;
            parser.tree_worker = worker;
        } else if (worker) parser.block_job = interval;
        else {
            parser.next_block = interval;
            parser.remaining = job->blocks;
        }
    }
    if (indexed) parser.syntax = syntax;
    parser.attach(arena+offsets[slot]);
    parser.gaps = gaps;
    parser.hashes = hashes;
    if (arm_parallel_types(parser.job->range)) parser.p.specifiers = specifiers;
    parser.compile();
}
#endif
