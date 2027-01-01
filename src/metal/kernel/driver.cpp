#include "lower.hpp"
#include "../arm64_macho.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <cstdlib>
#include <unistd.h>

namespace k64 {
using gpucc::Bytes;
using gpucc::MachImage;
using std::string;
using std::vector;
using std::runtime_error;
namespace fs = std::filesystem;
// Shared Metal buffers require page-aligned storage and a page-rounded
// length. Allocate once for both paths and keep the owner through the wait.
template<class T> struct Pages {
    using value_type=T;
    T* allocate(size_t n) {
        const size_t page=getpagesize();
        if (n>(SIZE_MAX-page)/sizeof(T)) throw std::bad_alloc();
        void* ptr=nullptr;
        if (posix_memalign(&ptr,page,(n*sizeof(T)+page-1)&~(page-1))) throw std::bad_alloc();
        return static_cast<T*>(ptr);
    }
    void deallocate(T* p,size_t) { free(p); }
};
using Ops=vector<Op,Pages<Op>>;
struct Function {
    string name, section;
    U alignment, weak, first, count;
    vector<string> refs;
};
struct Unit { fs::path path; vector<Function> functions; };

void read(Unit& u, const fs::path& path, Ops& ops) {
    std::ifstream in;
    in.exceptions(std::ios::failbit | std::ios::badbit);
    in.open(path,std::ios::binary);
    auto num=[&](){ U n; in.read(reinterpret_cast<char*>(&n),4); return n; };
    auto str=[&](){
        auto n=num();
        if (n>65536) throw runtime_error("invalid IR name");
        string s(n,'\0'); in.read(s.data(),n); return s;
    };
    if (num()!=magic) throw runtime_error("expected gpucc AArch64 IR");
    while (auto count=num()) {
        if (count>1u<<20 || ops.size()+count>1u<<24) throw runtime_error("IR batch too large");
        Function f{str(),str(),num(),num(),U(ops.size()),count};
        U refs=num();
        if (refs>count*3) throw runtime_error("invalid IR reference count");
        for (U i=0;i<refs;++i) f.refs.push_back(str());
        ops.resize(ops.size()+count);
        in.read(reinterpret_cast<char*>(ops.data()+f.first),sizeof(Op)*count);
        for (U i=f.first;i<ops.size();++i) {
            auto& op=ops[i];
            if (op.kind>Trap || op.bits>64 || (op.kind==Compare && (op.aux<32 || op.aux>41)) ||
                (op.kind==Barrier && op.aux>6) || (op.kind==Extend && op.aux>64))
                throw runtime_error("invalid AArch64 operation");
            for (auto a : {op.a,op.b,op.c})
                if (a.type>Reg || (a.type==Reg && (a.id<14 || a.id>17)) || (a.type==Symbol && a.id>=refs))
                    throw runtime_error("invalid AArch64 operand");
        }
        u.functions.push_back(std::move(f));
    }
}

Bytes object(const Unit& unit,const Ops& ops,const Packet* packets) {
    MachImage image;
    image.linux_abi=true;
    const char* names[]={".text",".rodata",".data",".bss"};
    for (U i=0;i<4;++i) image.sections[i].section=names[i];
    vector<Bytes> payloads(image.sections.size());
    std::map<std::string_view,U> ids;
    vector<U> positions;
    for (auto& f:unit.functions) {
        U sec=image.custom(f.section,true,MachImage::text);
        payloads.resize(image.sections.size());
        auto& bytes=payloads[sec];
        positions.resize(f.count+1);
        positions[0]=0;
        for (U j=0;j<f.count;++j) {
            auto& p=packets[f.first+j];
            if ((!p.count && j) || p.count>28 || p.branch>p.count || p.fixups>3)
                throw runtime_error("invalid AArch64 packet");
            positions[j+1]=positions[j]+p.count;
        }
        U size=positions.back()*4;
        U start=image.allocate(sec,size,std::max(f.alignment,4u));
        bytes.resize(start+size);
        U id=image.add(f.name,sec,start,false,f.weak ? 0x80 : 0);
        image.symbols[id].size=size;
        ids.emplace(f.name,id);
        for (U j=0;j<f.count;++j) {
            auto& p=packets[f.first+j];
            auto at=start+4*positions[j];
            memcpy(bytes.data()+at,p.word,4*p.count);
            if (p.branch) {
                U target=ops[f.first+j].aux;
                if (target>=f.count) throw runtime_error("invalid AArch64 branch target");
                U delta=positions[target]-(positions[j]+p.branch-1);
                U word=0x14000000|(delta&0x03ffffff);
                memcpy(bytes.data()+at+4*(p.branch-1),&word,4);
            }
        }
    }
    for (U i=0;i<unit.functions.size();++i) {
        auto& f=unit.functions[i];
        auto symbol=image.symbols[i];
        U cursor=symbol.offset;
        auto& fix=image.sections[symbol.section].fixups;
        for (U j=f.first;j<f.first+f.count;++j) {
            auto& p=packets[j];
            for (U k=0;k<p.fixups;++k) {
                auto& name=f.refs.at(p.symbol[k]);
                if (!ids.count(name)) ids.emplace(name,image.add(name));
                U id=ids.at(name), off=cursor+4*p.at[k];
                if (p.at[k]>=p.count) throw runtime_error("invalid fixup");
                if (p.word[p.at[k]]==0x94000000) fix.push_back({off,MachImage::branch,id});
                else {
                    fix.push_back({off,MachImage::page,id});
                    fix.push_back({off+4,MachImage::pageoff,id});
                }
            }
            cursor+=4*p.count;
        }
    }
    return image.elf(payloads,{});
}

#ifdef __APPLE__
using Dispatch=std::function<double(Op*,Packet*,size_t)>;
Dispatch prepare_metal(const fs::path& library);
#endif
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point from,Clock::time_point to) {
    return std::chrono::duration<double,std::milli>(to-from).count();
}
int run(int argc,char** argv) {
    if (argc<4 || argc>5 || (argc==5 && string(argv[4])!="--check") ||
        (string(argv[1])!="--cpu" && string(argv[1])!="--metal"))
        throw runtime_error("gpucc-kernel-arm64 --cpu|--metal IR_DIR OUT_DIR [--check]");
    auto start=Clock::now();
    bool gpu=string(argv[1])=="--metal";
    bool check=argc==5 && string(argv[4])=="--check";
#ifdef __APPLE__
    // Hide device discovery and pipeline creation behind IR loading.
    std::future<Dispatch> pending;
    if (gpu) pending=std::async(std::launch::async,prepare_metal,
        fs::canonical(argv[0]).parent_path()/"kernel.metallib");
#endif
    vector<Unit> units;
    Ops ops;
    // The file size is a cheap upper bound that avoids reallocating the
    // operation table while flattening hundreds of translation units.
    uint64_t bytes_in=0;
    for (auto& entry:fs::recursive_directory_iterator(argv[2])) {
        if (entry.path().extension()==".gir") bytes_in+=entry.file_size();
    }
    if (bytes_in>1ull<<30) throw runtime_error("IR batch too large");
    ops.reserve(bytes_in/sizeof(Op));
    U count=0;
    for (auto& entry:fs::recursive_directory_iterator(argv[2])) {
        if (entry.path().extension()!=".gir") continue;
        Unit u{entry.path().lexically_relative(argv[2]).replace_extension(".o")};
        read(u,entry.path(),ops);
        if (u.functions.empty()) continue;
        count+=u.functions.size();
        units.push_back(std::move(u));
    }
    if (ops.empty()) throw runtime_error("no kernel functions");
    vector<Packet,Pages<Packet>> packets(ops.size());
    auto loaded=Clock::now();
    double gpu_ms=0;
    if (gpu) {
#ifdef __APPLE__
        gpu_ms=pending.get()(ops.data(),packets.data(),ops.size());
#else
        throw runtime_error("Metal requires macOS");
#endif
    }
    if (!gpu || check) for (size_t i=0;i<ops.size();++i) {
        Encoder e{};
        e.lower(ops[i]);
        if (gpu) {
            auto& p=packets[i];
            if (e.p.count>28 || e.p.count!=p.count || p.branch!=e.p.branch || p.fixups!=e.p.fixups ||
                memcmp(e.p.word,p.word,4*p.count) || memcmp(e.p.at,p.at,4*p.fixups) ||
                memcmp(e.p.symbol,p.symbol,4*p.fixups)) throw runtime_error("Metal mismatch at "+std::to_string(i));
        } else packets[i]=e.p;
    }
    auto lowered=Clock::now();
    size_t bytes=0;
    for (auto& unit:units) {
        auto output=fs::path(argv[3])/unit.path;
        fs::create_directories(output.parent_path());
        auto elf=object(unit,ops,packets.data());
        std::ofstream out;
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out.open(output,std::ios::binary);
        out.write(reinterpret_cast<const char*>(elf.data()),elf.size());
        out.close();
        bytes+=elf.size();
    }
    auto finish=Clock::now();
    std::cout<<argv[1]<<" functions="<<count<<" units="<<units.size()<<" ops="<<ops.size()<<" elf_bytes="<<bytes
             <<" load_ms="<<ms(start,loaded)<<" gpu_ms="<<gpu_ms<<" lower_ms="<<ms(loaded,lowered)
             <<" write_ms="<<ms(lowered,finish)<<" wall_ms="<<ms(start,finish)<<(check && gpu ? " verified" : "")<<"\n";
    return 0;
}
} // namespace k64
int main(int argc,char** argv) {
    try { return k64::run(argc,argv); }
    catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
