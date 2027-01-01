#pragma once
#include <mutex>
#include <unordered_map>

// Included by compiler.cpp after the host parser and Workspace definitions.
namespace gpucc {

static_assert(sizeof(SavedToken) == 24);
static size_t token_storage(uint32_t count, uint32_t length) {
    // Page alignment allows a shared Metal view without a staging copy.
    return (sizeof(SavedToken)*count + length + 16383) & ~size_t(16383);
}

void TokenPrefix::save(const TokenStreamSoA& ts, const TuDesc& td, uint32_t n) {
    uint32_t first = td.tok_start;
    capacity = token_storage(n, bytes.size());
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 16384, capacity)) throw std::bad_alloc();
    storage.reset(static_cast<SavedToken*>(ptr), free);
    count = n;
    for (uint32_t i = 0; i < n; ++i) {
        auto j = first+i, m = ts.d_match[j];
        if (m != UINT32_MAX && (m < first || m >= first+n))
            throw std::runtime_error("delimiter crosses declaration checkpoint");
        storage.get()[i] = {ts.d_val[j], ts.d_off[j]-td.pp_off, ts.d_len[j],
                           m == UINT32_MAX ? m : m-first, ts.d_flags[j], ts.d_kind[j], 0};
    }
    memcpy(storage.get()+n, bytes.data(), bytes.size());
}

void TokenPrefix::restore(const TokenStreamSoA& ts, const TuDesc& td) const {
    uint32_t first = td.tok_start;
    for (uint32_t i = 0; i < count; ++i) {
        const auto& t = storage.get()[i];
        ts.d_kind[first+i] = t.kind;
        ts.d_flags[first+i] = t.flags;
        ts.d_len[first+i] = t.len;
        ts.d_val[first+i] = t.value;
        ts.d_off[first+i] = t.off + td.pp_off;
        ts.d_match[first+i] = t.match == UINT32_MAX ? t.match : t.match+first;
    }
}

// A declaration checkpoint owns its input bytes and tables. Never retain a
// pointer into a worker's arena or a Metal buffer across pipeline batches.
struct DeclPrefix : TokenPrefix {
    uint32_t source, start, tokens, flags, bss;
    std::vector<TypeRec> types;
    std::vector<FieldRec> fields;
    std::vector<FuncParamRec> params;
    std::vector<SymRec> symbols;
    std::vector<FuncJob> jobs;
    std::vector<CustomSecRec> sections;
    std::vector<CustomDataItem> items;
    std::vector<RelocRec> relocs;
    std::vector<char> synth;
    Bytes data, rodata;
    int32_t names[TU_SYM_HASH_CAP], tags[TU_SYM_HASH_CAP];

    static size_t size(const TuEnv& e, uint32_t n, uint32_t length) {
        return sizeof(DeclPrefix) + length + e.num_types*sizeof(TypeRec) + e.num_fields*sizeof(FieldRec)
             + e.num_params*sizeof(FuncParamRec) + e.num_syms*sizeof(SymRec) + n*sizeof(FuncJob)
             + e.num_custom_secs*sizeof(CustomSecRec) + e.num_cdata_items*sizeof(CustomDataItem)
             + e.num_data_relocs*sizeof(RelocRec) + e.synth_used + e.data_size + e.rodata_size;
    }

    DeclPrefix(const TuEnv& e, const FuncJob* jobs_, uint32_t n, const TuDesc& td, uint32_t next, uint32_t length)
        : source(td.pp_off), start(td.tok_start), tokens(next-start), flags(e.compile_flags), bss(e.bss_size),
          types(e.types, e.types+e.num_types),
          fields(e.fields, e.fields+e.num_fields), params(e.params, e.params+e.num_params),
          symbols(e.syms, e.syms+e.num_syms), jobs(jobs_, jobs_+n),
          sections(e.custom_secs, e.custom_secs+e.num_custom_secs),
          items(e.cdata_items, e.cdata_items+e.num_cdata_items),
          relocs(e.data_relocs, e.data_relocs+e.num_data_relocs), synth(e.synth_names, e.synth_names+e.synth_used),
          data(e.data, e.data+e.data_size), rodata(e.rodata, e.rodata+e.rodata_size) {
        bytes.assign(e.wave_src+source, length);
        memcpy(names, e.sym_hash, sizeof(names));
        memcpy(tags, e.tag_hash, sizeof(tags));
    }

    bool matches(const TokenStreamSoA& ts, const TuDesc& td, uint32_t limit, uint32_t mode) const {
        return flags == mode && tokens < td.tok_count && bytes.size() <= limit &&
               ts.d_off[td.tok_start+tokens] == td.pp_off + bytes.size() &&
               !memcmp(ts.d_src+td.pp_off, bytes.data(), bytes.size());
    }

    void restore(TuEnv& e, Workspace& w, const TuDesc& td, uint32_t& count) const {
        auto copy = [](const auto& src, auto* dst) {
            std::copy(src.begin(), src.end(), dst);
            return uint32_t(src.size());
        };
        e.num_types = copy(types, e.types);
        e.num_fields = copy(fields, e.fields);
        e.num_params = copy(params, e.params);
        e.num_syms = copy(symbols, e.syms);
        e.num_custom_secs = copy(sections, e.custom_secs);
        e.num_cdata_items = copy(items, e.cdata_items);
        e.num_data_relocs = copy(relocs, e.data_relocs);
        e.synth_used = copy(synth, e.synth_names);
        e.data_size = copy(data, e.data);
        e.rodata_size = copy(rodata, e.rodata);
        e.bss_size = bss;
        count = copy(jobs, w.jobs);
        memcpy(e.sym_hash, names, sizeof(names));
        memcpy(e.tag_hash, tags, sizeof(tags));
        if (td.pp_off == source && td.tok_start == start && (!count || w.jobs[0].tu_id == td.tu_id))
            return;

        // Source offsets and token indices have different bases. Synthetic
        // names and data/relocation offsets already refer to TU-local pools.
        auto rebase = [&](uint32_t& off, uint32_t len) {
            if (len && !(off & 0x80000000u)) off = td.pp_off + (off-source);
        };
        for (uint32_t i = 0; i < e.num_fields; ++i)
            rebase(e.fields[i].name_off, e.fields[i].name_len);
        for (uint32_t i = 0; i < e.num_params; ++i)
            rebase(e.params[i].name_off, e.params[i].name_len);
        for (uint32_t i = 0; i < e.num_custom_secs; ++i)
            rebase(e.custom_secs[i].name_off, e.custom_secs[i].name_len);
        for (uint32_t i = 0; i < e.num_syms; ++i) {
            auto& s = e.syms[i];
            rebase(s.name_off, s.name_len);
            rebase(s.asm_name_off, s.asm_name_len);
            rebase(s.alias_off, s.alias_len);
            // Inline assembly and boolean specializations use token
            // indices. Constant helpers store the value in these fields.
            if (s.is_inline_asm == 1 || s.is_inline_asm == 4) {
                s.body_start = td.tok_start + (s.body_start-start);
                s.body_end = td.tok_start + (s.body_end-start);
            }
        }
        for (uint32_t i = 0; i < count; ++i) {
            auto& j = w.jobs[i];
            j.tu_id = td.tu_id;
            j.body_start = td.tok_start + (j.body_start-start);
            j.body_end = td.tok_start + (j.body_end-start);
        }
    }
};

// The complete state after kernel helper selection, before any function
// has generated code or changed the set of referenced symbols.
struct KernelState : DeclPrefix {
    std::vector<uint32_t> roots;
    std::vector<char> assembly;
    std::vector<uint32_t> offsets, lengths;
    uint32_t has_asm;
    size_t charge;
    bool used = true;

    KernelState(const TuEnv& e, const Workspace& w, const TuDesc& td, uint32_t count,
                const std::vector<uint32_t>& queue, size_t size)
        : DeclPrefix(e, w.jobs, count, td, td.tok_start+td.tok_count, td.pp_len),
          roots(queue), assembly(e.asm_text, e.asm_text+e.asm_text_used),
          offsets(e.top_asm_offs, e.top_asm_offs+e.num_top_asms),
          lengths(e.top_asm_lens, e.top_asm_lens+e.num_top_asms),
          has_asm(e.has_real_asm), charge(size) {}
};

struct DeclCache::Impl {
    struct Slot {
        unsigned uses = 0, misses = 0;
        bool building = false;
        size_t size = 0;
        std::shared_ptr<const DeclPrefix> prefix;
    };
    std::mutex mutex;
    std::unordered_map<uint64_t, Slot> slots;
    std::unordered_map<std::string, std::unique_ptr<KernelState>> states;
    size_t state_bytes = 0, state_budget = 0;
    size_t retained = 0, token_bytes = 0, token_budget = 0;
    static constexpr size_t budget = 256u << 20;
    static constexpr uint32_t step = 256u << 10, levels = 10;
};

DeclCache::DeclCache() : impl(new Impl) {}
DeclCache::~DeclCache() = default;
size_t DeclCache::bytes() const { return impl->retained; }
size_t DeclCache::token_bytes() const { return impl->token_bytes; }
size_t DeclCache::state_bytes() const { return impl->state_bytes; }

void DeclCache::begin(size_t token_budget, size_t state_budget) {
    auto& c = *impl;
    c.state_budget = state_budget;
    c.state_bytes = 0;
    for (auto it = c.states.begin(); it != c.states.end();) {
        auto& state = *it->second;
        if (!state.used || state.charge > state_budget - c.state_bytes) {
            it = c.states.erase(it);
            continue;
        }
        c.state_bytes += state.charge;
        state.used = false;
        ++it;
    }
    if (token_budget != c.token_budget) {
        c.slots.clear();
        c.token_budget = token_budget;
    }
    c.retained = c.token_bytes = 0;
    for (auto it = c.slots.begin(); it != c.slots.end();) {
        auto& s = it->second;
        // Expire one-off candidates and stale prefixes. An edit outside
        // the sample should be able to establish a new checkpoint.
        if (!s.prefix || (s.uses - s.misses < 2 && !s.prefix->replayed)) {
            it = c.slots.erase(it);
            continue;
        }
        s.prefix->replayed = false;
        c.retained += s.size;
        c.token_bytes += s.prefix->capacity;
        s.uses = s.misses = 0;
        s.building = false;
        ++it;
    }
}

bool DeclCache::restore(const std::string& file, const TokenStreamSoA& ts, const TuDesc& td,
                        Workspace& w, TuEnv& e, uint32_t& count, std::vector<uint32_t>& roots) {
    auto& c = *impl;
    // The manifest has unique paths. Other workers can rehash the map,
    // but only this worker can replace the entry for this file.
    KernelState* state;
    {
        std::lock_guard lock(c.mutex);
        auto it = c.states.find(file);
        if (it == c.states.end()) return false;
        state = it->second.get();
    }
    if (state->flags != e.compile_flags || state->tokens != td.tok_count ||
        state->bytes.size() != td.pp_len || memcmp(ts.d_src+td.pp_off, state->bytes.data(), td.pp_len)) {
        std::lock_guard lock(c.mutex);
        c.state_bytes -= state->charge;
        c.states.erase(file);
        return false;
    }
    state->used = true;
    state->restore(e, w, td, count);
    e.has_real_asm = state->has_asm;
    e.asm_text_used = state->assembly.size();
    e.num_top_asms = state->offsets.size();
    std::copy(state->assembly.begin(), state->assembly.end(), e.asm_text);
    std::copy(state->offsets.begin(), state->offsets.end(), e.top_asm_offs);
    std::copy(state->lengths.begin(), state->lengths.end(), e.top_asm_lens);
    roots = state->roots;
    return true;
}

void DeclCache::save(const std::string& file, const TuDesc& td, const Workspace& w, const TuEnv& e,
                     uint32_t count, const std::vector<uint32_t>& roots) {
    if (e.pack_sp || e.pack_align || e.num_types > e.max_types || e.num_fields > e.max_fields ||
        e.num_params > e.max_params || e.synth_used > e.synth_cap || e.data_size > e.data_cap ||
        e.rodata_size > e.rodata_cap || e.asm_text_used > e.asm_text_cap ||
        e.num_top_asms > std::size(e.top_asm_offs)) return;
    size_t size = DeclPrefix::size(e, count, td.pp_len) + sizeof(KernelState) - sizeof(DeclPrefix)
                + e.asm_text_used + (2*e.num_top_asms+roots.size())*sizeof(uint32_t) + file.size();
    auto& c = *impl;
    {
        std::lock_guard lock(c.mutex);
        if (size > c.state_budget - c.state_bytes) return;
        c.state_bytes += size;
    }
    auto state = std::make_unique<KernelState>(e, w, td, count, roots, size);
    std::lock_guard lock(c.mutex);
    c.states.emplace(file, std::move(state));
}

void DeclCache::parse(const TokenStreamSoA& ts, TuDesc& td, Workspace& w, TuEnv& e,
                      uint32_t limit, CompileStats& stats) {
    auto& c = *impl;
    uint32_t levels = std::min(limit / Impl::step, Impl::levels);
    if (!levels) return;
    // Sample the prefix for candidate selection only. A collision cannot
    // make unrelated files share declarations: matches compares every byte.
    uint64_t keys[Impl::levels];
    uint64_t hash = 14695981039346656037ULL;
    for (uint32_t i = 0; i < levels; ++i) {
        for (uint32_t j = i*Impl::step; j < (i+1)*Impl::step; j += 4096) {
            uint64_t sample;
            memcpy(&sample, ts.d_src + td.pp_off + j, sizeof(sample));
            hash = (hash ^ sample) * 1099511628211ULL;
        }
        keys[i] = hash;
    }
    std::shared_ptr<const DeclPrefix> prefix;
    uint32_t save = 0, hit = 0;
    {
        std::lock_guard lock(c.mutex);
        for (uint32_t i = 0; i < levels; ++i) {
            auto& slot = c.slots[keys[i]];
            ++slot.uses;
            if (slot.prefix) {
                prefix = slot.prefix;
                hit = i+1;
                save = 0;
            } else if (slot.uses >= 3 && !slot.building && c.retained < Impl::budget) save = i+1;
        }
        if (save) c.slots[keys[save-1]].building = true;
    }
    if (hit && prefix->matches(ts, td, limit, e.compile_flags)) {
        prefix->restore(e, w, td, stats.functions);
        stats.shared_tokens = prefix->tokens;
        if (prefix->count) stats.prefix = prefix;
        td.tok_start += prefix->tokens;
        td.tok_count -= prefix->tokens;
    } else if (hit) {
        std::lock_guard lock(c.mutex);
        ++c.slots[keys[hit-1]].misses;
    }
    if (!save) return;

    auto& count = stats.functions;
    auto start = td.tok_start - stats.shared_tokens;
    uint32_t next = td.pp_off + save*Impl::step;
    run_tu_decl_pass_dev(ts, td, e, w.jobs, std::size(w.jobs), count, &w.sc.dscr, count, &next);
    if (td.error_code || next < td.tok_start || next >= td.tok_start + td.tok_count ||
        count >= std::size(w.jobs)) throw std::runtime_error("declaration checkpoint failed");
    e.single_threaded = 1;
    td.tok_count -= next - td.tok_start;
    td.tok_start = next;
    uint32_t length = ts.d_off[next] - td.pp_off;
    // Packing stacks and assembly pools are deliberately not serialized.
    // Continue parsing this unit normally when a prefix cannot be saved.
    if (length > limit || next <= start || (ts.d_kind[next-1] != TK_SEMI && ts.d_kind[next-1] != TK_RBRACE) ||
        e.pack_sp || e.pack_align || e.asm_text_used || e.num_types > e.max_types ||
        e.num_fields > e.max_fields || e.num_params > e.max_params || e.num_syms > e.max_syms ||
        e.num_custom_secs > e.max_custom_secs || e.num_cdata_items >= e.max_cdata_items ||
        e.num_data_relocs > e.max_data_relocs || e.data_size > e.data_cap ||
        e.rodata_size > e.rodata_cap || e.synth_used > e.synth_cap) return;
    size_t size = DeclPrefix::size(e, count, length);
    size_t token_size = token_storage(next-start, length);
    bool store_tokens = false;
    {
        std::lock_guard lock(c.mutex);
        if (c.retained + size > Impl::budget) return;
        c.retained += size;
        if (c.token_bytes + token_size <= c.token_budget) {
            store_tokens = true;
            c.token_bytes += token_size;
        }
    }
    TuDesc base = td;
    base.tok_start = start;
    // Keep the large inline hash tables out of the control block. A file
    // hint can hold a weak reference long after this checkpoint expires.
    std::shared_ptr<DeclPrefix> saved(new DeclPrefix(e, w.jobs, count, base, next, length));
    if (store_tokens) {
        saved->save(ts, base, next-start);
        stats.prefix = saved;
    }
    std::lock_guard lock(c.mutex);
    c.slots[keys[save-1]].size = size;
    c.slots[keys[save-1]].prefix = std::move(saved);
}
} // namespace gpucc
