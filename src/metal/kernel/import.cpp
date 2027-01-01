// Optional LLVM 21 bridge for Kbuild. Split at whole function boundaries
// before instruction selection. Leave unsupported definitions, data and
// module assembly in a residual module for llc.
#include "ir.hpp"
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/FileSystem.h>
#include <fstream>
#include <set>
#include <map>
#include <iostream>
#include <stdexcept>
using namespace llvm;
namespace k64 {
using std::string;
using std::vector;
static U width(Type* t) {
    if (t->isVoidTy()) return 0;
    if (t->isPointerTy()) return 64;
    if (!t->isIntegerTy() || t->getIntegerBitWidth()>64) throw "non-scalar";
    return t->getIntegerBitWidth();
}
static Arg imm(Wide v) { return {Immediate,0,v}; }
static Arg slot(U offset) { return {Slot,offset,0}; }
static void abi(const AttributeList& attr, U n, CallingConv::ID conv) {
    if (conv!=CallingConv::C || n>16) throw "calling-convention";
    for (U i=0; i<n; ++i)
        if (attr.hasParamAttr(i,Attribute::StructRet) || attr.hasParamAttr(i,Attribute::ByVal) ||
            attr.hasParamAttr(i,Attribute::InReg) || attr.hasParamAttr(i,Attribute::Nest))
            throw "indirect-ABI";
}

struct FunctionIR {
    const DataLayout& dl;
    Function& f;
    vector<Op> ops;
    vector<string> names;
    std::set<GlobalValue*> refs;
    std::map<Value*,Arg> values;
    std::map<BasicBlock*,U> blocks;
    vector<std::pair<U,BasicBlock*>> edges;
    U frame=0, scratch=0, index_scratch=UINT32_MAX;

    U reserve(U count=8,U alignment=8) {
        if (alignment>16 || count>2048 || frame>2048) throw "frame";
        U pos = (frame+alignment-1)&~(alignment-1);
        frame = pos+count;
        return pos;
    }
    Arg symbol(StringRef name) {
        if (name.empty() || name.front()==1) throw "asm-name";
        for (U i=0;i<names.size();++i) if (names[i]==name) return {Symbol,i,0};
        names.push_back(name.str());
        return {Symbol,U(names.size()-1),0};
    }
    Arg get(Value* v) {
        auto it = values.find(v);
        if (it!=values.end()) return it->second;
        if (auto* ci=dyn_cast<ConstantInt>(v)) {
            width(ci->getType());
            return imm(ci->getZExtValue());
        }
        if (isa<ConstantPointerNull>(v) || isa<UndefValue>(v)) return {};
        if (auto* global=dyn_cast<GlobalValue>(v)) {
            if (global->isThreadLocal() || global->hasExternalWeakLinkage()) throw "weak/TLS";
            refs.insert(global);
            return symbol(global->getName());
        }
        if (auto* ce=dyn_cast<ConstantExpr>(v)) {
            if (ce->isCast() && width(v->getType())==64 && width(ce->getOperand(0)->getType())==64)
                return get(ce->getOperand(0));
            if (auto* gep=dyn_cast<GEPOperator>(ce)) {
                APInt off(64,0);
                if (!gep->accumulateConstantOffset(dl,off)) throw "constant-GEP";
                Arg a = get(gep->getPointerOperand());
                if (a.type==Symbol || a.type==Immediate) { a.value+=off.getZExtValue(); return a; }
                if (a.type==Zero) return imm(off.getZExtValue());
            }
        }
        throw "constant";
    }
    void add(U kind, U bits=0, U dst=0, U aux=0, Arg a={}, Arg b={}, Arg c={}) {
        ops.push_back({kind,bits,dst,aux,a,b,c});
    }
    // Parallel phi moves use a shared per-frame scratch range. Edge blocks
    // keep the copies out of untaken paths, including critical edges.
    void edge(BasicBlock* from,BasicBlock* to) {
        U pos=scratch;
        for (auto& phi:to->phis()) {
            add(Move,width(phi.getType()),pos,0,get(phi.getIncomingValueForBlock(from)));
            pos+=8;
        }
        pos=scratch;
        for (auto& phi:to->phis()) {
            add(Move,64,get(&phi).id,0,slot(pos));
            pos+=8;
        }
        edges.emplace_back(ops.size(),to);
        add(Jump);
    }
    void call(CallInst& ci, U w, U dst) {
        auto arg=[&](U i){return get(ci.getArgOperand(i));};
        if (ci.isInlineAsm()) {
            auto* in=cast<InlineAsm>(ci.getCalledOperand());
            StringRef str=StringRef(in->getAsmString()).trim(), constraint=in->getConstraintString();
            if (str.empty() && !w && !ci.arg_size()) return;
            if (str=="brk 0x800" && !w) return add(Trap);
            if (constraint=="=r" && w==64 && (str=="mrs $0, sp_el0" || str=="mrs $0, daif"))
                return add(ReadSys,64,dst,str=="mrs $0, daif");
            if (str=="msr daif, ${0:x}" && constraint=="rZ") return add(WriteSys,0,0,0,arg(0));
            const char* barrier[]={"dmb ish","dmb ishld","dsb ishst","dsb ish","isb","msr daifset, #3","msr daifclr, #3"};
            for (U i=0;i<7;++i) if (str==barrier[i] && !w && !ci.arg_size()) return add(Barrier,0,0,i);
            if (constraint=="=*Q,rZ,~{memory}" && ci.arg_size()==2) {
                if (str=="stlrb ${1:w}, $0") return add(Release,8,0,0,arg(0),arg(1));
                if (str=="stlr ${1:w}, $0") return add(Release,32,0,0,arg(0),arg(1));
                if (str=="stlr ${1:x}, $0") return add(Release,64,0,0,arg(0),arg(1));
            }
            if (constraint=="=r,r,i" && w==64 && str=="bic\t$0, $1, $2")
                return add(BitClear,64,dst,0,arg(0),arg(1));
            if (constraint=="=r,*Q,~{memory}" && ci.arg_size()==1) {
                if ((str=="ldar $0, $1" && w==64) || (str=="ldar ${0:w}, $1" && w==32) ||
                    (str=="ldarb ${0:w}, $1" && w==8) || (str=="ldarh ${0:w}, $1" && w==16))
                    return add(Acquire,w,dst,0,arg(0));
            }
            throw "asm";
        }
        auto id=ci.getIntrinsicID();
        if (id) {
            switch (id) {
            case Intrinsic::lifetime_start: case Intrinsic::lifetime_end: case Intrinsic::assume: return;
            case Intrinsic::memcpy: case Intrinsic::memmove: case Intrinsic::memset:
                if (!cast<ConstantInt>(ci.getArgOperand(3))->isZero()) throw "volatile-mem";
                for (U i=0;i<3;++i) add(Pass,64,0,i,arg(i));
                return add(Call,0,0,0,symbol(id==Intrinsic::memcpy ? "memcpy" : id==Intrinsic::memmove ? "memmove" : "memset"));
            case Intrinsic::ctpop: return add(Pop,w,dst,0,arg(0));
            case Intrinsic::usub_sat: return add(USubSat,w,dst,0,arg(0),arg(1));
            case Intrinsic::read_register: {
                auto* id=cast<MetadataAsValue>(ci.getArgOperand(0))->getMetadata();
                auto* reg=dyn_cast<MDNode>(id);
                if (!reg || reg->getNumOperands()!=1 || !isa<MDString>(reg->getOperand(0)) ||
                    cast<MDString>(reg->getOperand(0))->getString()!="sp" || w!=64) throw "register";
                return add(Move,64,dst,0,{Frame,0,0});
            }
            case Intrinsic::bswap: return add(Bswap,w,dst,0,arg(0));
            case Intrinsic::ctlz: case Intrinsic::cttz:
                return add(id==Intrinsic::ctlz ? Clz : Ctz,w,dst,0,arg(0));
            case Intrinsic::umin: case Intrinsic::umax: case Intrinsic::smin: case Intrinsic::smax:
                return add(id==Intrinsic::umin ? UMin : id==Intrinsic::umax ? UMax :
                           id==Intrinsic::smin ? Min : Max,w,dst,0,arg(0),arg(1));
            case Intrinsic::fshl: case Intrinsic::fshr:
                if (ci.getArgOperand(0)!=ci.getArgOperand(1) || (w!=32 && w!=64)) throw "funnel";
                return add(Rotate,w,dst,id==Intrinsic::fshl,arg(0),arg(2));
            default: throw "intrinsic";
            }
        }
        abi(ci.getAttributes(),ci.arg_size(),ci.getCallingConv());
        if (ci.isMustTailCall() || ci.hasOperandBundles()) throw "call-attrs";
        for (U i=0;i<ci.arg_size();++i) add(Pass,width(ci.getArgOperand(i)->getType()),0,i,arg(i));
        add(Call,w,dst,0,get(ci.getCalledOperand()));
    }
    void lower(Instruction& ins) {
        auto* bb=ins.getParent();
        auto w=width(ins.getType());
        U dst=w ? get(&ins).id : 0;
        auto a=[&](U i){return get(ins.getOperand(i));};
        switch (ins.getOpcode()) {
        case Instruction::PHI: case Instruction::Alloca: return;
        case Instruction::Ret:
            if (auto* v=cast<ReturnInst>(ins).getReturnValue()) return add(Return,width(v->getType()),0,0,get(v));
            return add(Return);
        case Instruction::Unreachable: return add(Trap);
        case Instruction::Br: {
            auto& br=cast<BranchInst>(ins);
            if (br.isUnconditional()) return edge(bb,br.getSuccessor(0));
            auto test=ops.size();
            add(JumpZero,1,0,0,get(br.getCondition()));
            edge(bb,br.getSuccessor(0));
            ops[test].aux=ops.size();
            return edge(bb,br.getSuccessor(1));
        }
        case Instruction::Switch: {
            auto& sw=cast<SwitchInst>(ins);
            for (auto v:sw.cases()) {
                add(Compare,width(sw.getCondition()->getType()),scratch,ICmpInst::ICMP_EQ,
                    get(sw.getCondition()),get(v.getCaseValue()));
                auto test=ops.size();
                add(JumpZero,1,0,0,slot(scratch));
                edge(bb,v.getCaseSuccessor());
                ops[test].aux=ops.size();
            }
            return edge(bb,sw.getDefaultDest());
        }
        case Instruction::Call: return call(cast<CallInst>(ins),w,dst);
        case Instruction::Load: case Instruction::Store: {
            if (ins.isAtomic()) throw "atomic";
            bool load=isa<LoadInst>(ins);
            U bits=load ? w : width(ins.getOperand(0)->getType());
            if (bits!=1 && bits!=8 && bits!=16 && bits!=32 && bits!=64) throw "memory-width";
            if (load) return add(Load,bits,dst,0,a(0));
            return add(Store,bits,0,0,a(1),a(0));
        }
        case Instruction::GetElementPtr: {
            auto& gep=cast<GetElementPtrInst>(ins);
            SmallMapVector<Value*,APInt,4> scales;
            APInt off(64,0);
            if (!gep.collectOffset(dl,64,scales,off)) throw "GEP";
            Arg base=get(gep.getPointerOperand());
            for (auto& [v,scale]:scales) {
                if (scale.getActiveBits()>32) throw "stride";
                Arg index=get(v);
                if (width(v->getType())!=64) {
                    if (index_scratch==UINT32_MAX) index_scratch=reserve();
                    add(Extend,64,index_scratch,width(v->getType()),index);
                    index=slot(index_scratch);
                }
                add(Index,64,dst,scale.getZExtValue(),base,index);
                base=slot(dst);
            }
            if (!off.isZero()) add(Add,64,dst,0,base,imm(off.getZExtValue()));
            else if (scales.empty()) add(Move,64,dst,0,base);
            return;
        }
        case Instruction::ICmp:
            return add(Compare,width(ins.getOperand(0)->getType()),dst,cast<ICmpInst>(ins).getPredicate(),a(0),a(1));
        case Instruction::Select: return add(Select,w,dst,0,a(0),a(1),a(2));
        case Instruction::SExt: return add(Extend,w,dst,width(ins.getOperand(0)->getType()),a(0));
        case Instruction::Freeze: case Instruction::ZExt: case Instruction::Trunc:
        case Instruction::IntToPtr: case Instruction::PtrToInt: case Instruction::BitCast:
            return add(Move,w,dst,0,a(0));
#define BIN(k) case Instruction::k: return add(k,w,dst,0,a(0),a(1))
        BIN(Add); BIN(Sub); BIN(Mul); BIN(UDiv); BIN(SDiv); BIN(URem); BIN(SRem);
        BIN(Shl); BIN(LShr); BIN(AShr); BIN(Xor); BIN(And); BIN(Or);
#undef BIN
        default: throw "opcode";
        }
    }
    // Compute live ranges on the lowered CFG (including split phi edges).
    // A backward walk stops at any reaching definition. Linear intervals
    // deliberately overapproximate disjoint paths, so reused slots can
    // never overlap along a back edge.
    void allocate(U slots) {
        struct Range { U index, first, last; };
        vector<Range> ranges;
        for (U i=0;i<slots;++i) ranges.push_back({i,UINT32_MAX,0});
        vector<vector<U>> preds(ops.size());
        for (U j=0;j<ops.size();++j) {
            auto& op=ops[j];
            if (op.kind==Jump || op.kind==JumpZero) preds.at(op.aux).push_back(j);
            if (op.kind!=Jump && op.kind!=Return && j+1<ops.size()) preds[j+1].push_back(j);
            if (op.dst>=4096) {
                auto& r=ranges.at(op.dst-4096);
                r.first=std::min(r.first,j); r.last=j;
            }
        }
        vector<U> seen(ops.size()),work;
        vector<vector<U>> uses(slots);
        for (U j=0;j<ops.size();++j)
            for (auto& a:{ops[j].a,ops[j].b,ops[j].c})
                if (a.type==Slot && a.id>=4096) uses.at(a.id-4096).push_back(j);
        for (auto& r:ranges) {
            if (r.first==UINT32_MAX) throw "missing-def";
            for (U j:uses[r.index]) {
                r.first=std::min(r.first,j); r.last=std::max(r.last,j);
                work.insert(work.end(),preds[j].begin(),preds[j].end());
            }
            while (!work.empty()) {
                U j=work.back(); work.pop_back();
                if (seen[j]==r.index+1) continue;
                seen[j]=r.index+1;
                r.first=std::min(r.first,j); r.last=std::max(r.last,j);
                if (ops[j].dst!=4096+r.index) work.insert(work.end(),preds[j].begin(),preds[j].end());
            }
        }
        std::sort(ranges.begin(),ranges.end(),[](auto a,auto b){return a.first<b.first;});
        vector<U> last,offsets,locations(slots);
        // x14-x17 are free between calls. x18 is reserved and x9-x13
        // belong to the operation being encoded. Include both ends of
        // each interval in the test, so IP0 and IP1 cannot cross veneers.
        vector<U> calls(ops.size()+1);
        for (U j=0;j<ops.size();++j) calls[j+1]=calls[j]+(ops[j].kind==Call);
        U busy[4]={};
        for (auto r:ranges) {
            if (calls[r.last+1]==calls[r.first]) {
                U n=0;
                while (n<4 && busy[n]>r.first) ++n;
                if (n<4) {
                    locations[r.index]=reg_base+14+n;
                    busy[n]=r.last+1;
                    continue;
                }
            }
            U i=0;
            while (i<last.size() && last[i]>=r.first) ++i;
            if (i==last.size()) { last.push_back(0); offsets.push_back(reserve()); }
            last[i]=r.last;
            locations[r.index]=offsets[i];
        }
        for (auto& op:ops) {
            if (op.dst>=4096) op.dst=locations.at(op.dst-4096);
            for (auto a:{&op.a,&op.b,&op.c})
                if (a->type==Slot && a->id>=4096) {
                    a->id=locations.at(a->id-4096);
                    if (a->id>=reg_base) { a->type=Reg; a->id-=reg_base; }
                }
        }
        frame=(frame+15)&~15u;
        if (frame>1536) throw "frame";
        ops[0].aux=frame;
        if (!frame && !calls.back() && f.arg_size()<=8) {
            ops[0].aux=UINT32_MAX;
            for (auto& op:ops) if (op.kind==Return) op.aux=1;
        }
    }
    void plan() {
        if (f.isVarArg() || f.hasFnAttribute(Attribute::Naked) || f.hasComdat() || f.hasPersonalityFn() ||
            f.hasPrefixData() || f.hasPrologueData() || f.hasGC() || f.getName().starts_with("\1") ||
            (f.hasSection() && f.getSection()!=".text" && f.getSection()!=".init.text" &&
            f.getSection()!=".exit.text" && f.getSection()!=".ref.text")) throw "function-attrs";
        if (!f.hasInternalLinkage() && !f.hasExternalLinkage() && !f.hasWeakLinkage()) throw "linkage";
        if (f.getAlign().valueOrOne().value()>4096) throw "alignment";
        abi(f.getAttributes(),f.arg_size(),f.getCallingConv());
        width(f.getReturnType());
        U temps=0;
        for (auto& bb:f) {
            if (isa<SwitchInst>(bb.getTerminator())) temps=std::max(temps,1u);
            if (bb.hasAddressTaken()) throw "block-address";
            temps=std::max(temps,U(std::distance(bb.phis().begin(),bb.phis().end())));
            for (auto& ins:bb) if (auto* ci=dyn_cast<CallInst>(&ins)) {
                if (ci->arg_size()>8) frame=std::max(frame,U(ci->arg_size()-8)*8);
            }
        }
        U next=4096;
        add(Enter);
        for (auto& arg:f.args()) {
            U pos=next++;
            values[&arg]=slot(pos);
            add(Incoming,width(arg.getType()),pos,arg.getArgNo());
        }
        scratch=reserve(temps*8);
        for (auto& bb:f) for (auto& ins:bb) {
            if (auto* ai=dyn_cast<AllocaInst>(&ins)) {
                auto size=ai->getAllocationSize(dl);
                if (!ai->isStaticAlloca() || !size || size->isScalable() || size->getFixedValue()>2048) throw "alloca";
                values[ai]={Frame,reserve(size->getFixedValue(),ai->getAlign().value()),0};
            } else if (!ins.getType()->isVoidTy()) values[&ins]=slot(next++);
        }

        for (auto& bb:f) {
            blocks[&bb]=ops.size();
            for (auto& ins:bb) lower(ins);
        }
        for (auto& [site,bb]:edges) ops[site].aux=blocks.at(bb);
        allocate(next-4096);
    }
};

void split(Module& m, const string& path) {
    if (!m.getTargetTriple().isAArch64() || !m.getTargetTriple().isOSLinux() ||
        !m.getDataLayout().isLittleEndian()) throw std::runtime_error("requires AArch64 Linux IR");
    std::ofstream out(path+".gir",std::ios::binary), local(path+".local"), report(path+".tsv");
    auto num=[&](U i){out.write(reinterpret_cast<const char*>(&i),4);};
    auto str=[&](StringRef s){num(s.size()); out.write(s.data(),s.size());};
    num(magic);
    std::set<GlobalValue*> refs;
    std::set<const GlobalObject*> aliased;
    for (auto& alias:m.aliases()) aliased.insert(alias.getAliaseeObject());
    // Clang rewrites local direct calls to fastcc after inlining. Restore
    // the C ABI on both sides before a call crosses the partition.
    for (auto& fn:m) if (fn.hasLocalLinkage() && fn.getCallingConv()==CallingConv::Fast) {
        if (!llvm::all_of(fn.users(),[&](auto* u) {
            auto* ci=dyn_cast<CallInst>(u);
            return ci && ci->getCalledFunction()==&fn;
        })) continue;
        fn.setCallingConv(CallingConv::C);
        for (auto* u:fn.users()) cast<CallInst>(u)->setCallingConv(CallingConv::C);
    }
    vector<Function*> selected;
    for (auto& fn:m) {
        if (fn.isDeclaration()) continue;
        report<<fn.getName().str()<<'\t'<<fn.getInstructionCount()<<'\t';
        try {
            if (aliased.count(&fn)) throw "alias";
            // An assembler .set alias needs its definition in the same object.
            auto& assembly=m.getModuleInlineAsm();
            if (assembly.find(".set")!=string::npos && assembly.find(","+fn.getName().str()+"\n")!=string::npos)
                throw "asm-alias";
            FunctionIR ir{m.getDataLayout(),fn};
            ir.plan();
            selected.push_back(&fn);
            refs.insert(&fn);
            refs.insert(ir.refs.begin(),ir.refs.end());
            num(ir.ops.size());
            str(fn.getName());
            str(fn.getSection());
            num(fn.getAlign().valueOrOne().value());
            num(fn.hasWeakLinkage());
            num(ir.names.size());
            for (auto& name:ir.names) str(name);
            out.write(reinterpret_cast<const char*>(ir.ops.data()),sizeof(Op)*ir.ops.size());
            report<<"gpu\t"<<ir.frame<<'\n';
        } catch (const char* reason) { report<<reason<<"\t0\n"; }
    }
    num(0);
    // Promote only cross-object locals, then restore their binding after
    // the partial link. Retain exact names for module assembly references.
    for (auto* v:refs) if (v->hasLocalLinkage()) {
        local<<v->getName().str()<<'\n';
        v->setLinkage(GlobalValue::ExternalLinkage);
        v->setVisibility(GlobalValue::HiddenVisibility);
        v->setDSOLocal(true);
    }
    for (auto* fn:selected) {
        fn->deleteBody();
        fn->setLinkage(GlobalValue::ExternalLinkage);
        fn->setSection("");
    }
    if (!out || !local || !report || verifyModule(m,&errs())) throw std::runtime_error("invalid split");
    std::error_code ec;
    raw_fd_ostream bc(path+".bc",ec,sys::fs::OF_None);
    if (ec) throw std::runtime_error(ec.message());
    WriteBitcodeToFile(m,bc);
}
} // namespace k64

int main(int argc,char** argv) {
    if (argc!=3) { errs()<<"usage: import-arm64 input.ll output-prefix\n"; return 2; }
    LLVMContext ctx;
    SMDiagnostic diag;
    auto module=parseIRFile(argv[1],diag,ctx);
    if (!module) { diag.print(argv[0],errs()); return 1; }
    try { k64::split(*module,argv[2]); }
    catch (const std::exception& e) { errs()<<e.what()<<"\n"; return 1; }
}
