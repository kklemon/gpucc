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
    // vld1q_u8_x4 loads four consecutive vectors, unlike vld4q_u8.
    char list = 0;
    if (extra != key.npos && suffix.size() == extra+3 && suffix[extra+1] == 'x' &&
        suffix.back() >= '2' && suffix.back() <= '4' && (op == "vld1" || op == "vst1")) {
        list = suffix.back();
        suffix = modifier;
        modifier = {};
        extra = key.npos;
    }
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
    auto tuple = [&](bool quad, char count) -> uint16_t {
        if (count == '1') return vector(*type,quad);
        auto it = alias_records.find(type->vector(quad)+"x"+count+"_t");
        if (it == alias_records.end()) throw std::runtime_error("missing ARM64 NEON group");
        auto group = build_layout(ts,sources.at(it->second));
        if (group == ARM_INVALID) throw std::runtime_error("invalid ARM64 NEON group");
        return uint16_t(group);
    };
    if (op.size() == 4 && (op.substr(0,3) == "vld" || op.substr(0,3) == "vst") &&
        op[3] >= '1' && op[3] <= '4') {
        bool load = op[1] == 'l';
        uint16_t group = tuple(q,list ? list : op[3]);
        if (list) return load ? declare_op(ARM_VLD_LIST,group,{ptr}) :
                                declare_op(ARM_VST_LIST,ARM_VOID,{ptr,group});
        if (modifier == "lane")
            return declare_op(load ? ARM_VLD_LANE : ARM_VST_LANE,
                              load ? group : uint16_t(ARM_VOID),{ptr,group,ARM_INT});
        if (load && modifier == "dup") return declare_op(ARM_VLD_DUP,group,{ptr});
        if (!modifier.empty()) return false;
        if (load) return declare_op(ARM_VLD,group,{ptr});
        return declare_op(ARM_VST,ARM_VOID,{ptr,group});
    }
    if (modifier.empty() && type->bits == 8 && op.size() == 6 && op.substr(0,5) == "vqtbl" &&
        op.back() >= '1' && op.back() <= '4')
        return declare_op(ARM_VTBL,v,{tuple(true,op.back()),mask});
    if (modifier.empty() && type->bits < (q ? 128 : 64) && op.size() >= 4 &&
        (op.substr(0,4) == "vuzp" || op.substr(0,4) == "vtrn" || op.substr(0,4) == "vzip")) {
        unsigned family = op[1] == 'u' ? 0 : op[1] == 't' ? 1 : 2;
        if (op.size() == 4 && type->bits < 64)
            return declare_op(ARM_VUZP+family,tuple(q,'2'),{v,v});
        if (op.size() == 5 && (op[4] == '1' || op[4] == '2'))
            return declare_op((op[4] == '1' ? ARM_VUZP1 : ARM_VUZP2)+family,v,{v,v});
        return false;
    }
    auto resize = [&](unsigned bits, bool quad, bool uns = false) {
        return vector(*element(std::string(1,uns ? 'u' : type->suffix[0])+std::to_string(bits)),quad);
    };
    // Long multiplies widen the result and the optional accumulator.
    // The lane source has an independent width (lane versus laneq).
    if (!fp && type->bits < 64 && (op == "vmul" || op == "vmla" || op == "vmls" ||
        op == "vmull" || op == "vmlal" || op == "vmlsl" || op == "vqdmulh" || op == "vqrdmulh")) {
        bool wide = op == "vmull" || op == "vmlal" || op == "vmlsl";
        bool sat = op == "vqdmulh" || op == "vqrdmulh";
        bool accum = op == "vmla" || op == "vmls" || op == "vmlal" || op == "vmlsl";
        if ((wide && q) || (sat && ((t & 1) || type->bits == 8))) return false;
        bool high = wide && (modifier == "high" || modifier.substr(0,5) == "high_");
        if (high) modifier.remove_prefix(modifier.size() == 4 ? 4 : 5);
        if (!modifier.empty() && type->bits == 8) return false;
        uint16_t code = op == "vmul" ? ARM_VMUL : op == "vmla" ? ARM_VMLA : op == "vmls" ? ARM_VMLS :
                        op == "vmull" ? ARM_VMULL : op == "vmlal" ? ARM_VMLAL : op == "vmlsl" ? ARM_VMLSL :
                        op == "vqdmulh" ? ARM_VQDMULH : ARM_VQRDMULH;
        uint16_t result = wide ? resize(type->bits*2,true) : v;
        uint16_t input = high ? vector(*type,true) : v;
        if (modifier == "lane" || modifier == "laneq") {
            auto source = vector(*type,modifier == "laneq");
            code |= ARM_VINDEX;
            return accum ? declare_op(code,result,{result,input,source,ARM_INT}) :
                           declare_op(code,result,{input,source,ARM_INT});
        }
        if (!modifier.empty() && modifier != "n") return false;
        uint16_t rhs = modifier.empty() ? input : t;
        return accum ? declare_op(code,result,{result,input,rhs}) : declare_op(code,result,{input,rhs});
    }
    if (!fp && !q && type->bits < 64 && op == "vshll" && (modifier == "n" || modifier == "high_n"))
        return declare_op(ARM_VSHLL,resize(type->bits*2,true),{vector(*type,modifier == "high_n"),ARM_INT});
    if (modifier == "lane") {
        if (op == "vget") return declare_op(ARM_VGET,t,{v,ARM_INT});
        if (op == "vset") return declare_op(ARM_VSET,v,{t,v,ARM_INT});
        return false;
    }
    if (modifier == "n") {
        if (op == "vdup" || op == "vmov") return declare_op(ARM_VDUP,v,{t});
        if (fp) return false;
        if (!q && type->bits > 8 && (op == "vshrn" || op == "vrshrn" || op == "vqshrn" ||
            op == "vqrshrn" || op == "vqshrun" || op == "vqrshrun")) {
            bool uns = op == "vqshrun" || op == "vqrshrun";
            if (uns && (t & 1)) return false;
            uint16_t code = op == "vshrn" ? ARM_VSHRN : op == "vrshrn" ? ARM_VRSHRN :
                            op == "vqshrn" ? ARM_VQSHRN : op == "vqrshrn" ? ARM_VQRSHRN :
                            op == "vqshrun" ? ARM_VQSHRUN : ARM_VQRSHRUN;
            return declare_op(code,resize(type->bits/2,false,uns),{vector(*type,true),ARM_INT});
        }
        if (op == "vqshlu" && !(t & 1)) return declare_op(ARM_VQSHLU,mask,{v,ARM_INT});
        if (op == "vqshl") return declare_op(ARM_VQSHL,v,{v,ARM_INT});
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
        if (op == "vaddw") return declare_op(ARM_VADDW,result,{result,input});
        if (op == "vsubw") return declare_op(ARM_VSUBW,result,{result,input});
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
    if (op == "vmul" && fp) return declare_op(ARM_VMATH+TK_STAR,v,{v,v});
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
    if (!fp && !q && type->bits > 8 &&
        (op == "vaddhn" || op == "vsubhn" || op == "vraddhn" || op == "vrsubhn")) {
        auto src = vector(*type,true);
        return declare_op(op == "vaddhn" ? ARM_VADDHN : op == "vsubhn" ? ARM_VSUBHN :
                          op == "vraddhn" ? ARM_VRADDHN : ARM_VRSUBHN,resize(type->bits/2,false),{src,src});
    }
    if (!fp && type->bits < 64) {
        if (op == "vclz") return declare_op(ARM_VCLZ,v,{v});
        if (op == "vcnt" && type->bits == 8) return declare_op(ARM_VCNT,v,{v});
        if (op == "vpaddl") return declare_op(ARM_VPADDL,resize(type->bits*2,q),{v});
        if (op == "vpadal") {
            auto result = resize(type->bits*2,q);
            return declare_op(ARM_VPADAL,result,{result,v});
        }
        if (op == "vhadd") return declare_op(ARM_VHADD,v,{v,v});
        if (op == "vhsub") return declare_op(ARM_VHSUB,v,{v,v});
        if (op == "vrhadd") return declare_op(ARM_VRHADD,v,{v,v});
        if (op == "vabd") return declare_op(ARM_VABD,v,{v,v});
        if (op == "vmax") return declare_op(ARM_VMAX,v,{v,v});
        if (op == "vmin") return declare_op(ARM_VMIN,v,{v,v});
    }
    if (!fp) {
        if (op == "vabs" && !(t & 1)) return declare_op(ARM_VABS,v,{v});
        if (op == "vcltz" && !(t & 1)) return declare_op(ARM_VCLTZ,mask,{v});
        if (op == "vtst") return declare_op(ARM_VTST,mask,{v,v});
        if (op == "vpadd" && (q || type->bits < 64)) return declare_op(ARM_VPADD,v,{v,v});
        if (op == "vaddv" && (q || type->bits < 64)) return declare_op(ARM_VADDV,t,{v});
        if (op == "vshl") return declare_op(ARM_VMATH+TK_SHL,v,{v,vector(*element("s"+std::to_string(type->bits)),q)});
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
