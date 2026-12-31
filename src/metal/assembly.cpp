#include <cerrno>
#include <numeric>
#include <stdexcept>
#include "assembly.hpp"
#include "selection.hpp"

namespace gpucc {
using std::runtime_error;
using std::string_view;

uint32_t Assembly::save(string_view name) {
    uint32_t off = pack.strs.size();
    pack.strs.insert(pack.strs.end(), name.begin(), name.end());
    return off;
}

void Assembly::add(const TuEnv& e, const char* src, uint32_t sid, const IrOp* ops, uint32_t n) {
    const auto& sym = e.syms[sid];
    auto name = symbol_name(e, src, sym);
    host_asm::MiniFuncDesc f{};
    f.sym_id = sid;
    f.linkage = sym.linkage;
    f.is_weak = sym.is_weak;
    f.name_off = save(name);
    f.name_len = name.size();
    if (sym.section >= SEC_FIRST_CUSTOM) {
        auto& sec = e.custom_secs[sym.section - SEC_FIRST_CUSTOM];
        f.sec_off = save({tu_str_ptr(e, src, sec.name_off), sec.name_len});
        f.sec_len = sec.name_len;
    }
    f.op_off = pack.ops.size();
    // Textual assembly is only known after inlining. Expand typed IR
    // here, then map original branch targets to the new indices.
    std::vector<uint32_t> positions(n+1);
    for (uint32_t i = 0; i < n; ++i) {
        positions[i] = pack.ops.size() - f.op_off;
        IrOp op = ops[i];
        if (op.op == IR_INT_CAST || op.op == IR_INT_BINARY || op.op == IR_INT_IMM) {
            IrOp expanded[3];
            X64IrRec rec{expanded, 0, 3};
            select_integer(op, rec);
            if (rec.overflow || !rec.pos) throw runtime_error("invalid integer operation");
            pack.ops.insert(pack.ops.end(), expanded, expanded + rec.pos);
            continue;
        } else if (op.op == IR_SCALAR_LOAD || op.op == IR_SCALAR_STORE) {
            X64IrRec rec{&op, 0, 1};
            scalar_memory(op, rec);
            if (rec.overflow || rec.pos != 1) throw runtime_error("invalid scalar operation");
        } else if (op.op == IR_BRANCH_ZERO) {
            pack.ops.push_back({IR_TEST_RR64, RAX, RAX, 0, 0, 0});
            op.op = IR_JCC;
            op.r1 = op.r1 ? CC_E : CC_NE;
        } else if (op.op == IR_CALL_SYM || op.op == IR_MOV_RIP_GOT || op.op == IR_MOV_SYM_32S ||
            (op.op == IR_LEA_RIP_RELOC && op.r2 == REL_SYM)) {
            if (op.imm >= e.num_syms) throw runtime_error("invalid asm symbol");
            auto target = symbol_name(e, src, e.syms[op.imm]);
            op.imm = (uint64_t(target.size()) << 32) | save(target);
        } else if (op.op == IR_CLABEL) {
            auto len = uint32_t(op.imm >> 32);
            op.imm = (uint64_t(len) << 32) | save({tu_str_ptr(e, src, uint32_t(op.imm)), len});
        } else if (op.op == IR_INLINE_ASM) {
            auto len = uint32_t(op.imm >> 32), off = uint32_t(op.imm);
            if (uint64_t(off) + len > e.asm_text_cap) throw runtime_error("invalid asm offset");
            op.imm = (uint64_t(len) << 32) | pack.asms.size();
            pack.asms.insert(pack.asms.end(), e.asm_text + off, e.asm_text + off + len);
        }
        if (op.op == IR_JMP || op.op == IR_JCC) {
            // The in-process assembler expects function-local absolute indices.
            op.imm = uint32_t(op.imm + i);
            if (op.imm > n) throw runtime_error("invalid asm branch");
        }
        pack.ops.push_back(op);
    }
    positions[n] = f.op_len = pack.ops.size() - f.op_off;
    pack.funcs.push_back(f);
    for (uint32_t i = 0; i < f.op_len; ++i) {
        auto& op = pack.ops[f.op_off+i];
        if (op.op == IR_JMP || op.op == IR_JCC) {
            op.imm = positions[op.imm];
            if (op.imm < f.op_len) pack.ops[f.op_off+op.imm].flags |= 1;
        }
    }
}

// Use Clang's integrated assembler for the requested object format.
// The input is assembler text. There is no C front end in this step.
// Anonymous files avoid pipe deadlocks and shared output filenames.
Bytes assemble_text(const std::string& source, const char* target) {
    auto close = [](FILE* f){ fclose(f); };
    using File = std::unique_ptr<FILE, decltype(close)>;
    File in(tmpfile(), close), out(tmpfile(), close), err(tmpfile(), close);
    if (!in || !out || !err || fwrite(source.data(), 1, source.size(), in.get()) != source.size() ||
        fseek(in.get(), 0, SEEK_SET)) throw runtime_error("cannot prepare assembler input");
    const char* args[] = {"clang", "-target", target, "-Wa,-L", "-c", "-x", "assembler", "-", "-o", "-", nullptr};
    posix_spawn_file_actions_t actions;
    int rc = posix_spawn_file_actions_init(&actions);
    pid_t pid;
    if (!rc) {
        rc = posix_spawn_file_actions_adddup2(&actions, fileno(in.get()), STDIN_FILENO);
        if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, fileno(out.get()), STDOUT_FILENO);
        if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, fileno(err.get()), STDERR_FILENO);
        if (!rc) rc = posix_spawnp(&pid, args[0], &actions, nullptr, const_cast<char**>(args), environ);
        posix_spawn_file_actions_destroy(&actions);
    }
    if (rc) throw runtime_error("cannot start assembler");
    int status;
    while (waitpid(pid, &status, 0) < 0)
        if (errno != EINTR) throw runtime_error("assembler wait failed");
    if (!WIFEXITED(status) || WEXITSTATUS(status)) {
        rewind(err.get());
        char buf[4096];
        throw runtime_error("assembler failed\n" + std::string(buf, fread(buf, 1, sizeof(buf), err.get())));
    }
    auto size = ftell(out.get());
    if (size <= 0) throw runtime_error("empty assembler output");
    Bytes obj(size);
    rewind(out.get());
    if (fread(obj.data(), 1, obj.size(), out.get()) != obj.size())
        throw runtime_error("cannot read assembler output");
    return obj;
}

Bytes Assembly::finish(TuEnv& e, const char* src, const std::vector<Alias>& resolved, bool& external) {
    if (pack.funcs.empty() && !e.num_top_asms) return {};
    host_asm::MiniTuSlice sl{};
    sl.compile_flags = e.compile_flags;
    sl.func_cnt = pack.funcs.size();
    sl.top_asm_off = pack.asms.size();
    for (uint32_t i = 0; i < e.num_top_asms; ++i) {
        const char* p = e.asm_text + e.top_asm_offs[i];
        pack.asms.insert(pack.asms.end(), p, p + e.top_asm_lens[i]);
    }
    sl.top_asm_len = pack.asms.size() - sl.top_asm_off;
    for (auto& f : pack.funcs) {
        auto& s = e.syms[f.sym_id];
        s.is_defined = 0;
        s.section = SEC_UNDEF;
        for (auto pair : resolved) {
            if (pair.target != f.sym_id) continue;
            auto& a = e.syms[pair.symbol];
            auto alias = symbol_name(e, src, a);
            pack.aliases.push_back({save(alias), uint32_t(alias.size()), f.name_off, f.name_len,
                                    a.linkage, a.is_weak, 0});
            a.is_alias = a.is_defined = 0;
            a.section = SEC_UNDEF;
        }
    }
    sl.alias_cnt = pack.aliases.size();
    if (!sl.top_asm_len) {
        std::vector<uint32_t> funcs(sl.func_cnt), aliases(sl.alias_cnt);
        std::iota(funcs.begin(), funcs.end(), 0);
        std::iota(aliases.begin(), aliases.end(), 0);
        Bytes obj;
        if (host_asm::assemble_mini_funcs_inproc(pack, sl, funcs, aliases, obj)) return obj;
    }
    external = true;
    return assemble_text(host_asm::serialize_mini_tu_to_gas(pack, sl), "x86_64-linux-gnu");
}

Bytes merge(Bytes main, const Bytes& extra) {
    if (extra.empty()) return main;
    Bytes obj;
    if (!host_elf::merge_elf64_objs(main.data(), main.size(), extra.data(), extra.size(), obj))
        throw runtime_error("cannot merge assembly object");
    return obj;
}
} // namespace gpucc
