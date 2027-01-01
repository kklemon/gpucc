#pragma once
#include "core/c_types.hpp"
#include "core/ir_op.hpp"
#include "core/types.hpp"
#include "core/x86_defs.hpp"
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace host_asm {

struct MiniFuncDesc {
    uint32_t sym_id;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t sec_off;
    uint32_t sec_len;
    uint32_t op_off;
    uint32_t op_len;
    uint8_t  linkage;
    uint8_t  is_weak;
    uint8_t  used_callee_mask;
    uint8_t  pad;
    int32_t  callee_save_base;
};

struct MiniAliasDesc {
    uint32_t name_off;
    uint32_t name_len;
    uint32_t tgt_off;
    uint32_t tgt_len;
    uint8_t  linkage;
    uint8_t  is_weak;
    uint16_t pad;
};

struct MiniTuSlice {
    uint32_t tu_id;
    uint32_t compile_flags;
    uint32_t func_off, func_cnt;
    uint32_t alias_off, alias_cnt;
    uint32_t top_asm_off, top_asm_len;
};

template <typename T>
class MiniPinnedVec {
public:
    MiniPinnedVec() = default;
    void set_external(const T* ptr, size_t n) {
        owned_.clear();
        ext_ptr_ = ptr;
        ext_sz_  = n;
    }
    void resize(size_t n) {
        ext_ptr_ = nullptr;
        ext_sz_  = 0;
        owned_.resize(n);
    }
    void clear() {
        ext_ptr_ = nullptr;
        ext_sz_  = 0;
        owned_.clear();
    }
    template <typename It>
    void assign(It first, It last) {
        ext_ptr_ = nullptr;
        ext_sz_  = 0;
        owned_.assign(first, last);
    }
    void push_back(const T& v) {
        if (ext_ptr_) {
            owned_.assign(ext_ptr_, ext_ptr_ + ext_sz_);
            ext_ptr_ = nullptr;
            ext_sz_  = 0;
        }
        owned_.push_back(v);
    }
    MiniPinnedVec& operator=(const std::vector<T>& v) {
        ext_ptr_ = nullptr;
        ext_sz_  = 0;
        owned_   = v;
        return *this;
    }
    MiniPinnedVec& operator=(std::vector<T>&& v) {
        ext_ptr_ = nullptr;
        ext_sz_  = 0;
        owned_   = std::move(v);
        return *this;
    }
    T* data() { return ext_ptr_ ? const_cast<T*>(ext_ptr_) : owned_.data(); }
    const T* data() const { return ext_ptr_ ? ext_ptr_ : owned_.data(); }
    size_t size() const { return ext_ptr_ ? ext_sz_ : owned_.size(); }
    bool empty() const { return size() == 0; }
    const T& operator[](size_t i) const { return data()[i]; }
    T& operator[](size_t i) { return data()[i]; }
private:
    const T* ext_ptr_ = nullptr;
    size_t   ext_sz_  = 0;
    std::vector<T> owned_;
};

struct MiniGasWavePack {
    std::vector<MiniTuSlice>     tus;
    MiniPinnedVec<MiniFuncDesc>  funcs;
    MiniPinnedVec<MiniAliasDesc> aliases;
    MiniPinnedVec<IrOp>          ops;
    MiniPinnedVec<char>          strs;
    MiniPinnedVec<char>          asms;
};

struct TuAsmInput {
    uint32_t tu_id;
    uint32_t compile_flags;
    uint32_t pp_off;
    std::vector<char>           src_slice;
    const std::vector<char>*    pch_src = nullptr;
    std::vector<SymRec>         syms;
    std::vector<uint8_t>        rodata;
    std::vector<uint8_t>        data;
    uint32_t                    bss_size;
    std::vector<RelocRec>       data_relocs;
    std::vector<char>           synth_names;
    std::vector<CustomSecRec>   custom_secs;
    std::vector<CustomDataItem> cdata_items;
    std::vector<char>           asm_text;
    std::vector<std::pair<uint32_t, uint32_t>> top_asms;
    std::vector<FuncJob>        jobs;
    std::vector<IrFuncMeta>     metas;
    std::vector<IrOp>           all_ops;
    std::vector<uint32_t>       func_op_offs;
};

inline void app_u64(std::string& out, uint64_t v) {
    char tmp[24];
    int p = 24;
    do { tmp[--p] = (char)('0' + (v % 10)); v /= 10; } while (v);
    out.append(tmp + p, 24 - p);
}

std::string serialize_mini_subset_to_gas(
    const MiniGasWavePack& pack,
    const MiniTuSlice& sl,
    const std::vector<uint32_t>& func_idxs,
    const std::vector<uint32_t>& alias_idxs,
    bool include_top_asm);

std::string serialize_mini_tu_to_gas(const MiniGasWavePack& pack, const MiniTuSlice& sl);

std::string serialize_tu_to_gas(const TuAsmInput& ti, const char* h_src);

bool assemble_gas_to_obj(const std::string& asm_src, uint32_t uid, std::vector<uint8_t>& out_obj);

} // namespace host_asm
