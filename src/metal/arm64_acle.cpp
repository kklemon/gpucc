#include "arm64.hpp"
#include <algorithm>
#include <stdexcept>

namespace gpucc {
namespace {
struct Element {
    std::string_view suffix;
    const char* name;
    unsigned bits;
    std::string vector(bool q) const {
        return std::string(name)+"x"+std::to_string((q ? 128 : 64)/bits);
    }
};

const Element* element(std::string_view suffix) {
    static constexpr Element types[] = {
        {"s8","int8",8}, {"u8","uint8",8}, {"s16","int16",16}, {"u16","uint16",16},
        {"s32","int32",32}, {"u32","uint32",32}, {"s64","int64",64}, {"u64","uint64",64},
        {"f16","float16",16}, {"f32","float32",32}, {"f64","float64",64}
    };
    for (auto& type : types) if (suffix == type.suffix) return &type;
    return nullptr;
}
}

// Resolve only the intrinsics used after the opt-in header. Expanding a
// prototype per operation and shape costs thousands of tokens in every
// translation unit, including files that never perform vector arithmetic.
bool ArmUnit::neon_call(const TokenStreamSoA& ts, uint32_t token) {
    std::string_view key(ts.d_src+ts.d_off[token],ts.d_len[token]);
    auto existing = symbols.find(key);
    if (existing != symbols.end()) return existing->second.neon != 0;
    auto sep = key.find('_');
    if (sep == key.npos || sep < 3) return false;
    bool q = key[sep-1] == 'q' && key.substr(0,sep) != "vceq";
    auto op = key.substr(0,sep-q);
    auto suffix = key.substr(sep+1);
    auto extra = suffix.rfind('_');
    auto modifier = extra == key.npos ? std::string_view{} : suffix.substr(0,extra);
    auto type = element(suffix.substr(extra == key.npos ? 0 : extra+1));
    if (!type || (extra != key.npos && modifier.empty())) return false;

    auto vector = [&](const Element& elem, bool quad) {
        auto it = aliases.find(elem.vector(quad)+"_t");
        if (it == aliases.end() || !arm_record(it->second.type) ||
            !records.at(it->second.type-ARM_RECORD).vector_mask)
            throw std::runtime_error("missing ARM64 vector type in arm_neon.h");
        return uint16_t(it->second.type);
    };
    auto declare_op = [&](uint16_t code, uint16_t result, std::initializer_list<uint16_t> args) {
        ArmPrototype sig{uint16_t(args.size()),result,0,{}};
        std::copy(args.begin(),args.end(),sig.args);
        symbols.emplace(key,ArmSignature{sig,token-1,UINT32_MAX,false,false,code});
        return true;
    };
    uint16_t v = vector(*type,q);
    uint16_t t = fields.at(records.at(v-ARM_RECORD).first_field).type;
    uint16_t ptr = arm_pointer_to(t);
    uint16_t mask = vector(*element("u"+std::to_string(type->bits)),q);
    bool fp = arm_fp(t);
    if (op == "vreinterpret") {
        // ACLE spells this one as destination_source.
        auto to = element(modifier);
        return to && declare_op(ARM_VREINTERPRET,vector(*to,q),{v});
    }
    if (op.size() == 4 && (op.substr(0,3) == "vld" || op.substr(0,3) == "vst") &&
        op[3] >= '1' && op[3] <= '4') {
        bool load = op[1] == 'l';
        uint16_t group = v;
        if (op[3] != '1') {
            auto name = type->vector(q)+"x"+op[3]+"_t";
            auto it = alias_records.find(name);
            if (it == alias_records.end()) return false;
            group = build_layout(ts,sources.at(it->second));
            if (group == ARM_INVALID) throw std::runtime_error("invalid ARM64 NEON group");
        }
        if (modifier == "lane")
            return declare_op(load ? ARM_VLD_LANE : ARM_VST_LANE,
                              load ? group : uint16_t(ARM_VOID),{ptr,group,ARM_INT});
        if (load && modifier == "dup") return declare_op(ARM_VLD_DUP,group,{ptr});
        if (!modifier.empty()) return false;
        if (load) return declare_op(ARM_VLD,group,{ptr});
        return declare_op(ARM_VST,ARM_VOID,{ptr,group});
    }
    if (modifier == "lane") {
        if (op == "vget") return declare_op(ARM_VGET,t,{v,ARM_INT});
        if (op == "vset") return declare_op(ARM_VSET,v,{t,v,ARM_INT});
        return false;
    }
    if (modifier == "n") {
        if (op == "vdup" || op == "vmov") return declare_op(ARM_VDUP,v,{t});
        if (fp) return false;
        if (!q && type->bits > 8 && (op == "vshrn" || op == "vrshrn")) {
            auto narrow = element(std::string(1,type->suffix[0])+std::to_string(type->bits/2));
            return declare_op(op == "vshrn" ? ARM_VSHRN : ARM_VRSHRN,
                              vector(*narrow,false),{vector(*type,true),ARM_INT});
        }
        if (op == "vshl") return declare_op(ARM_VSHL,v,{v,ARM_INT});
        if (op == "vshr") return declare_op(ARM_VSHR,v,{v,ARM_INT});
        if (op == "vrshr") return declare_op(ARM_VRSHR,v,{v,ARM_INT});
        if (op == "vsli") return declare_op(ARM_VSLI,v,{v,v,ARM_INT});
        if (op == "vsri") return declare_op(ARM_VSRI,v,{v,v,ARM_INT});
        if (op == "vsra") return declare_op(ARM_VSRA,v,{v,v,ARM_INT});
        if (op == "vrsra") return declare_op(ARM_VRSRA,v,{v,v,ARM_INT});
        return false;
    }
    if (!q && !fp && type->bits < 64 && (modifier.empty() || modifier == "high")) {
        auto wide = element(std::string(1,type->suffix[0])+std::to_string(type->bits*2));
        uint16_t result = vector(*wide,true), input = vector(*type,!modifier.empty());
        if (op == "vaddl") return declare_op(ARM_VADDL,result,{input,input});
        if (op == "vsubl") return declare_op(ARM_VSUBL,result,{input,input});
        if (op == "vabdl") return declare_op(ARM_VABDL,result,{input,input});
        if (op == "vmull") return declare_op(ARM_VMULL,result,{input,input});
        if (op == "vmovl") return declare_op(ARM_VMOVL,result,{input});
    }
    if (op == "vget" && !q && (modifier == "low" || modifier == "high"))
        return declare_op(modifier == "low" ? ARM_VLOW : ARM_VHIGH,v,{vector(*type,true)});
    if (!modifier.empty()) return false;
    if (op == "vcombine" && !q) return declare_op(ARM_VCOMBINE,vector(*type,true),{v,v});
    if (op == "vbsl") return declare_op(ARM_VBSL,v,{mask,v,v});
    if (op == "vext") return declare_op(ARM_VEXT,v,{v,v,ARM_INT});
    if (op == "vadd") return declare_op(ARM_VMATH+TK_PLUS,v,{v,v});
    if (op == "vsub") return declare_op(ARM_VMATH+TK_MINUS,v,{v,v});
    if (op == "vmul" && (fp || type->bits < 64)) return declare_op(ARM_VMATH+TK_STAR,v,{v,v});
    if (op == "vdiv" && fp) return declare_op(ARM_VMATH+TK_SLASH,v,{v,v});
    if (op == "vneg" && (fp || !(t & 1))) return declare_op(ARM_VMATH+ArmParser::neg,v,{v});
    if (op == "vceq") return declare_op(ARM_VMATH+TK_EQ,mask,{v,v});
    if (op == "vclt") return declare_op(ARM_VMATH+TK_LT,mask,{v,v});
    if (op == "vcle") return declare_op(ARM_VMATH+TK_LE,mask,{v,v});
    if (op == "vcgt") return declare_op(ARM_VMATH+TK_GT,mask,{v,v});
    if (op == "vcge") return declare_op(ARM_VMATH+TK_GE,mask,{v,v});
    if (!fp && !q && type->bits > 8 && (op == "vmovn" || op == "vqmovn" || op == "vqmovun")) {
        bool uns = op == "vqmovun";
        if (uns && (t & 1)) return false;
        auto narrow = element(std::string(1,uns ? 'u' : type->suffix[0])+std::to_string(type->bits/2));
        return declare_op(uns ? ARM_VQMOVUN : op == "vqmovn" ? ARM_VQMOVN : ARM_VMOVN,
                          vector(*narrow,false),{vector(*type,true)});
    }
    if (!fp && type->bits < 64) {
        if (op == "vhadd") return declare_op(ARM_VHADD,v,{v,v});
        if (op == "vhsub") return declare_op(ARM_VHSUB,v,{v,v});
        if (op == "vrhadd") return declare_op(ARM_VRHADD,v,{v,v});
        if (op == "vabd") return declare_op(ARM_VABD,v,{v,v});
        if (op == "vmax") return declare_op(ARM_VMAX,v,{v,v});
        if (op == "vmin") return declare_op(ARM_VMIN,v,{v,v});
    }
    if (!fp) {
        if (op == "vqadd") return declare_op(ARM_VQADD,v,{v,v});
        if (op == "vqsub") return declare_op(ARM_VQSUB,v,{v,v});
        if (op == "vand") return declare_op(ARM_VMATH+TK_AMP,v,{v,v});
        if (op == "vorr") return declare_op(ARM_VMATH+TK_PIPE,v,{v,v});
        if (op == "veor") return declare_op(ARM_VMATH+TK_CARET,v,{v,v});
        if (op == "vmvn" && type->bits < 64) return declare_op(ARM_VMATH+TK_TILDE,v,{v});
    }
    return false;
}
} // namespace gpucc
