#include "core/elf_format.hpp"
#include "core/experiments.hpp"
#include "driver/cli.hpp"
#include "driver/output_writer.hpp"
#include "linker/kernel/fast_bzimage.hpp"
#include "linker/kernel/gpu_kernel_link.hpp"
#include "host/asm/att_encoder.hpp"
#include "host/asm/mini_elf_builder.hpp"
#include "host/elf/ar_reader.hpp"
#include "host/elf/ar_writer.hpp"
#include "host/elf/elf_merge.hpp"
#include "host/verify/ir_elf_verify.hpp"
#include "host/asm/gas_serialize.cpp"
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

static int test_mini_elf_and_att_encoder() {
    using namespace host_mini_asm;
    MiniElfBuilder elf;
    uint32_t text_idx = elf.get_or_add_sec(".text", elf64::SHF_ALLOC | elf64::SHF_EXECINSTR, 16);
    HostX64Enc enc(elf.secs[text_idx].data, elf.secs[text_idx].relocs);
    MiniFuncAsmCtx fctx;

    const char* snippet =
        "pushq %rbp\n"
        "movq %rsp, %rbp\n"
        "movl $42, %eax\n"
        "popq %rbp\n"
        "ret\n";
    CHECK(match_or_emit_inline_asm(snippet, false, text_idx, &enc, &elf, &fctx));
    CHECK(match_or_emit_inline_asm(snippet, true,  text_idx, &enc, &elf, &fctx));
    CHECK(elf.secs[text_idx].data.size() >= 8);

    elf.define_func_sym("answer", LINK_EXTERN, 0, text_idx, 0, elf.secs[text_idx].data.size());

    std::vector<uint8_t> obj;
    elf.emit_elf(obj);
    CHECK(obj.size() >= sizeof(elf64::Ehdr));
    const auto* eh = reinterpret_cast<const elf64::Ehdr*>(obj.data());
    CHECK(memcmp(eh->e_ident, "\x7f""ELF", 4) == 0);
    CHECK(eh->e_type == elf64::ET_REL);
    CHECK(eh->e_machine == elf64::EM_X86_64);
    CHECK(eh->e_shnum >= 4);
    return 0;
}

static int test_elf_merge() {
    using namespace host_mini_asm;
    auto make_obj = [](const char* fn_name, uint8_t ret_imm) {
        MiniElfBuilder elf;
        uint32_t text_idx = elf.get_or_add_sec(".text", elf64::SHF_ALLOC | elf64::SHF_EXECINSTR, 16);
        HostX64Enc enc(elf.secs[text_idx].data, elf.secs[text_idx].relocs);
        enc.mov_ri64(RAX, ret_imm);
        enc.ret();
        elf.define_func_sym(fn_name, LINK_EXTERN, 0, text_idx, 0, elf.secs[text_idx].data.size());
        std::vector<uint8_t> out;
        elf.emit_elf(out);
        return out;
    };

    auto obj_a = make_obj("func_a", 7);
    auto obj_b = make_obj("func_b", 13);

    std::vector<uint8_t> merged;
    CHECK(host_elf::merge_elf64_objs(obj_a.data(), obj_a.size(), obj_b.data(), obj_b.size(), merged));
    CHECK(merged.size() >= sizeof(elf64::Ehdr));

    const auto* eh = reinterpret_cast<const elf64::Ehdr*>(merged.data());
    CHECK(memcmp(eh->e_ident, "\x7f""ELF", 4) == 0);
    CHECK(eh->e_type == elf64::ET_REL);

    // Verify both func_a and func_b exist in the merged symtab
    const auto* sh = reinterpret_cast<const elf64::Shdr*>(merged.data() + eh->e_shoff);
    bool found_a = false, found_b = false;
    for (uint16_t i = 0; i < eh->e_shnum; i++) {
        if (sh[i].sh_type == elf64::SHT_SYMTAB) {
            const auto* strtab = reinterpret_cast<const char*>(merged.data() + sh[sh[i].sh_link].sh_offset);
            const auto* syms = reinterpret_cast<const elf64::Sym*>(merged.data() + sh[i].sh_offset);
            size_t n = sh[i].sh_size / sizeof(elf64::Sym);
            for (size_t s = 0; s < n; s++) {
                const char* nm = strtab + syms[s].st_name;
                if (strcmp(nm, "func_a") == 0 && syms[s].st_shndx != elf64::SHN_UNDEF) found_a = true;
                if (strcmp(nm, "func_b") == 0 && syms[s].st_shndx != elf64::SHN_UNDEF) found_b = true;
            }
        }
    }
    CHECK(found_a && found_b);
    return 0;
}

static int test_ar_writer() {
    std::string tmp_path = "/tmp/gpucc_test_ar_" + std::to_string(getpid()) + ".a";
    std::vector<uint8_t> m1 = {'A', 'B', 'C'};
    std::vector<uint8_t> m2 = {'1', '2', '3', '4'};
    std::vector<std::string> names = {"short.o", "very_long_member_filename_exceeding_sixteen_bytes.o"};
    std::vector<const uint8_t*> ptrs = {m1.data(), m2.data()};
    std::vector<size_t> sizes = {m1.size(), m2.size()};

    CHECK(write_gnu_ar_archive(tmp_path, names, ptrs, sizes, false));

    std::ifstream ifs(tmp_path, std::ios::binary);
    CHECK(ifs.good());
    std::string data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    unlink(tmp_path.c_str());

    CHECK(data.size() > 8);
    CHECK(data.compare(0, 8, "!<arch>\n") == 0);
    CHECK(data.find("short.o/") != std::string::npos);
    CHECK(data.find("very_long_member_filename_exceeding_sixteen_bytes.o/") != std::string::npos);
    return 0;
}

static int test_cli_parser() {
    const char* argv_c[] = {
        "gpucc", "--arch=D", "--profile", "-I/tmp/inc", "-DFOO=1",
        "-funsigned-char", "-mcmodel=kernel", "-mno-sse", "-c", "foo.c", "-o", "foo.o"
    };
    int argc = (int)(sizeof(argv_c) / sizeof(argv_c[0]));
    std::vector<char*> argv(argc);
    for (int i = 0; i < argc; i++) argv[i] = const_cast<char*>(argv_c[i]);

    CliOpts opt;
    CHECK(parse_cli_opts(argc, argv.data(), opt));
    CHECK(opt.profile);
    CHECK(opt.compile_only);
    CHECK(opt.out_file == "foo.o");
    CHECK(opt.inputs.size() == 1 && opt.inputs[0] == "foo.c");
    CHECK((opt.compile_flags & CF_UNSIGNED_CHAR) != 0);
    CHECK((opt.compile_flags & CF_KERNEL_MODEL) != 0);
    CHECK((opt.compile_flags & CF_NO_SSE) != 0);
    CHECK(fast_stem("/a/b/hello.c") == "hello");

    // Test new testability CLI flags (-E, --dump-pp, --dump-tokens, --dump-ir, --verify*, --timeout-ms)
    {
        const char* argv2_c[] = {
            "gpucc", "-E", "--timeout-ms", "5000", "a.c", "-o", "a.i"
        };
        int argc2 = (int)(sizeof(argv2_c) / sizeof(argv2_c[0]));
        std::vector<char*> argv2(argc2);
        for (int i = 0; i < argc2; i++) argv2[i] = const_cast<char*>(argv2_c[i]);
        CliOpts o2;
        CHECK(parse_cli_opts(argc2, argv2.data(), o2));
        CHECK(o2.dump_pp);
        CHECK(!o2.dump_tokens && !o2.dump_ir);
        CHECK(o2.inputs.size() == 1 && o2.inputs[0] == "a.c");
        CHECK(o2.out_file == "a.i");
    }
    {
        const char* argv3_c[] = {
            "gpucc", "--dump-pp", "--dump-tokens", "--dump-ir", "--verify", "--timeout-ms=1234", "b.c"
        };
        int argc3 = (int)(sizeof(argv3_c) / sizeof(argv3_c[0]));
        std::vector<char*> argv3(argc3);
        for (int i = 0; i < argc3; i++) argv3[i] = const_cast<char*>(argv3_c[i]);
        CliOpts o3;
        CHECK(parse_cli_opts(argc3, argv3.data(), o3));
        CHECK(o3.dump_pp && o3.dump_tokens && o3.dump_ir);
        CHECK(o3.verify_ir && o3.verify_elf && o3.verify_braces);
        CHECK(o3.inputs.size() == 1 && o3.inputs[0] == "b.c");
    }
    {
        const char* argv4_c[] = { "gpucc", "--verify-ir", "--verify-elf", "c.c" };
        int argc4 = (int)(sizeof(argv4_c) / sizeof(argv4_c[0]));
        std::vector<char*> argv4(argc4);
        for (int i = 0; i < argc4; i++) argv4[i] = const_cast<char*>(argv4_c[i]);
        CliOpts o4;
        CHECK(parse_cli_opts(argc4, argv4.data(), o4));
        CHECK(o4.verify_ir && o4.verify_elf && !o4.verify_braces);
    }

    // Default standard must be -std=gnu17 (CF_STD_C17 without CF_STRICT_C99, is_c11 == true)
    {
        CliOpts def_opt;
        CHECK((def_opt.compile_flags & CF_STD_MASK) == CF_STD_C17);
        CHECK((def_opt.compile_flags & CF_STRICT_C99) == 0);
        CHECK(def_opt.is_c11);
        CHECK(cf_is_c11_plus(def_opt.compile_flags));
        CHECK(cf_is_c17_plus(def_opt.compile_flags));
        CHECK(!cf_is_c23(def_opt.compile_flags));
    }

    // Multi-standard -std=* matrix and -pthread flag tests
    auto parse_with_flags = [](std::initializer_list<const char*> args_list, CliOpts& out) -> bool {
        std::vector<char*> av;
        av.push_back(const_cast<char*>("gpucc"));
        for (const char* s : args_list) av.push_back(const_cast<char*>(s));
        av.push_back(const_cast<char*>("unit.c"));
        return parse_cli_opts((int)av.size(), av.data(), out);
    };

    // -std=c89
    {
        CliOpts o;
        CHECK(parse_with_flags({"-std=c89"}, o));
        CHECK((o.compile_flags & CF_STD_MASK) == CF_STD_C89);
        CHECK((o.compile_flags & CF_STRICT_C99) != 0);
        CHECK(!o.is_c11);
        CHECK(!cf_is_c11_plus(o.compile_flags));
    }
    // -std=c99
    {
        CliOpts o;
        CHECK(parse_with_flags({"-std=c99"}, o));
        CHECK((o.compile_flags & CF_STD_MASK) == 0);
        CHECK((o.compile_flags & CF_STRICT_C99) != 0);
        CHECK(!o.is_c11);
        CHECK(!cf_is_c11_plus(o.compile_flags));
    }
    // -std=c11
    {
        CliOpts o;
        CHECK(parse_with_flags({"-std=c11"}, o));
        CHECK((o.compile_flags & CF_STD_MASK) == CF_STD_C11);
        CHECK((o.compile_flags & CF_STRICT_C99) != 0);
        CHECK(o.is_c11);
        CHECK(cf_is_c11_plus(o.compile_flags));
        CHECK(!cf_is_c17_plus(o.compile_flags));
        CHECK(!cf_is_c23(o.compile_flags));
    }
    // -std=c17
    {
        CliOpts o;
        CHECK(parse_with_flags({"-std=c17"}, o));
        CHECK((o.compile_flags & CF_STD_MASK) == CF_STD_C17);
        CHECK((o.compile_flags & CF_STRICT_C99) != 0);
        CHECK(o.is_c11);
        CHECK(cf_is_c11_plus(o.compile_flags));
        CHECK(cf_is_c17_plus(o.compile_flags));
        CHECK(!cf_is_c23(o.compile_flags));
    }
    // -std=c23 and -std=c2x
    for (const char* std_flag : {"-std=c23", "-std=c2x"}) {
        CliOpts o;
        CHECK(parse_with_flags({std_flag}, o));
        CHECK((o.compile_flags & CF_STD_MASK) == CF_STD_C23);
        CHECK((o.compile_flags & CF_STRICT_C99) != 0);
        CHECK(o.is_c11);
        CHECK(cf_is_c11_plus(o.compile_flags));
        CHECK(cf_is_c17_plus(o.compile_flags));
        CHECK(cf_is_c23(o.compile_flags));
    }
    // -std=gnu11
    {
        CliOpts o;
        CHECK(parse_with_flags({"-std=c23", "-std=gnu11"}, o));
        CHECK((o.compile_flags & CF_STD_MASK) == CF_STD_C11);
        CHECK((o.compile_flags & CF_STRICT_C99) == 0);
        CHECK(o.is_c11);
        CHECK(cf_is_c11_plus(o.compile_flags));
        CHECK(!cf_is_c17_plus(o.compile_flags));
    }
    // -std=gnu17
    {
        CliOpts o;
        CHECK(parse_with_flags({"-std=c99", "-std=gnu17"}, o));
        CHECK((o.compile_flags & CF_STD_MASK) == CF_STD_C17);
        CHECK((o.compile_flags & CF_STRICT_C99) == 0);
        CHECK(o.is_c11);
        CHECK(cf_is_c17_plus(o.compile_flags));
        CHECK(!cf_is_c23(o.compile_flags));
    }
    // -std=gnu23
    {
        CliOpts o;
        CHECK(parse_with_flags({"-std=c11", "-std=gnu23"}, o));
        CHECK((o.compile_flags & CF_STD_MASK) == CF_STD_C23);
        CHECK((o.compile_flags & CF_STRICT_C99) == 0);
        CHECK(o.is_c11);
        CHECK(cf_is_c23(o.compile_flags));
    }
    // -pthread adds -D_REENTRANT=1 and forwards -pthread to linker
    {
        CliOpts o;
        CHECK(parse_with_flags({"-std=c11", "-pthread"}, o));
        bool found_reentrant = false;
        for (const auto& d : o.defines) {
            if (d == "_REENTRANT=1") found_reentrant = true;
        }
        bool found_pthread_link = false;
        for (const auto& lf : o.link_flags) {
            if (lf == "-pthread") found_pthread_link = true;
        }
        CHECK(found_reentrant);
        CHECK(found_pthread_link);
    }

    // Optimization level (-O*) and codegen control (-f*) CLI tests
    {
        // Default: no explicit -O flag -> cf_opt_level == 1, !cf_is_opt_o0, !cf_is_opt_size
        CliOpts def_o;
        CHECK((def_o.compile_flags & CF_OPT_EXPLICIT) == 0u);
        CHECK(cf_opt_level(def_o.compile_flags) == 1u);
        CHECK(!cf_is_opt_o0(def_o.compile_flags));
        CHECK(!cf_is_opt_size(def_o.compile_flags));
        CHECK(def_o.opt_level() == 1u && !def_o.is_opt_o0() && !def_o.is_opt_size());

        // -O0
        CliOpts o0;
        CHECK(parse_with_flags({"-O0"}, o0));
        CHECK((o0.compile_flags & CF_OPT_EXPLICIT) != 0u);
        CHECK(cf_opt_level(o0.compile_flags) == 0u);
        CHECK(cf_is_opt_o0(o0.compile_flags));
        CHECK(!cf_is_opt_size(o0.compile_flags));

        // -O, -O1, -Og
        for (const char* fl : {"-O", "-O1", "-Og"}) {
            CliOpts o1;
            CHECK(parse_with_flags({fl}, o1));
            CHECK((o1.compile_flags & CF_OPT_EXPLICIT) != 0u);
            CHECK(cf_opt_level(o1.compile_flags) == 1u);
            CHECK(!cf_is_opt_o0(o1.compile_flags));
            CHECK(!cf_is_opt_size(o1.compile_flags));
        }

        // -O2
        {
            CliOpts o2;
            CHECK(parse_with_flags({"-O2"}, o2));
            CHECK(cf_opt_level(o2.compile_flags) == 2u);
            CHECK(!cf_is_opt_o0(o2.compile_flags));
            CHECK(!cf_is_opt_size(o2.compile_flags));
        }

        // -Os, -Oz
        for (const char* fl : {"-Os", "-Oz"}) {
            CliOpts os;
            CHECK(parse_with_flags({fl}, os));
            CHECK(cf_opt_level(os.compile_flags) == 2u);
            CHECK(!cf_is_opt_o0(os.compile_flags));
            CHECK(cf_is_opt_size(os.compile_flags));
        }

        // -O3, -O4
        for (const char* fl : {"-O3", "-O4"}) {
            CliOpts o3;
            CHECK(parse_with_flags({fl}, o3));
            CHECK(cf_opt_level(o3.compile_flags) == 3u);
            CHECK(!cf_is_opt_o0(o3.compile_flags));
            CHECK(!cf_is_opt_size(o3.compile_flags));
            CHECK((o3.compile_flags & CF_FAST_MATH) == 0u);
        }

        // -Ofast
        {
            CliOpts of;
            CHECK(parse_with_flags({"-Ofast"}, of));
            CHECK(cf_opt_level(of.compile_flags) == 3u);
            CHECK(!cf_is_opt_o0(of.compile_flags));
            CHECK(!cf_is_opt_size(of.compile_flags));
            CHECK((of.compile_flags & CF_FAST_MATH) != 0u);
        }

        // Last-flag-wins overrides across -O* levels
        {
            CliOpts o;
            CHECK(parse_with_flags({"-O3", "-O0"}, o));
            CHECK(cf_opt_level(o.compile_flags) == 0u);
            CHECK(cf_is_opt_o0(o.compile_flags));
            CHECK(!cf_is_opt_size(o.compile_flags));
        }
        {
            CliOpts o;
            CHECK(parse_with_flags({"-O0", "-O2"}, o));
            CHECK(cf_opt_level(o.compile_flags) == 2u);
            CHECK(!cf_is_opt_o0(o.compile_flags));
        }
        {
            CliOpts o;
            CHECK(parse_with_flags({"-Os", "-O3"}, o));
            CHECK(cf_opt_level(o.compile_flags) == 3u);
            CHECK(!cf_is_opt_size(o.compile_flags));
        }
        {
            CliOpts o;
            CHECK(parse_with_flags({"-Ofast", "-O2"}, o));
            CHECK(cf_opt_level(o.compile_flags) == 2u);
            CHECK((o.compile_flags & CF_FAST_MATH) == 0u);
        }
        {
            CliOpts o;
            CHECK(parse_with_flags({"-ffast-math", "-O2"}, o));
            CHECK(cf_opt_level(o.compile_flags) == 2u);
            CHECK((o.compile_flags & CF_FAST_MATH) != 0u);
        }
        {
            CliOpts o;
            CHECK(parse_with_flags({"-Ofast", "-fno-fast-math"}, o));
            CHECK(cf_opt_level(o.compile_flags) == 3u);
            CHECK((o.compile_flags & CF_FAST_MATH) == 0u);
        }

        // All -f* / -fno-* flags and last-flag-wins overrides
        {
            CliOpts o;
            CHECK(parse_with_flags({
                "-fwrapv", "-fno-strict-aliasing", "-fno-inline",
                "-fno-unroll-loops", "-fno-tree-vectorize", "-fomit-frame-pointer", "-ffast-math"
            }, o));
            CHECK((o.compile_flags & CF_WRAPV) != 0u);
            CHECK((o.compile_flags & CF_NO_STRICT_ALIASING) != 0u);
            CHECK((o.compile_flags & CF_NO_INLINE) != 0u);
            CHECK((o.compile_flags & CF_NO_UNROLL_LOOPS) != 0u);
            CHECK((o.compile_flags & CF_NO_VECTORIZE) != 0u);
            CHECK((o.compile_flags & CF_OMIT_FRAME_PTR) != 0u);
            CHECK((o.compile_flags & CF_FAST_MATH) != 0u);
        }
        {
            CliOpts o;
            CHECK(parse_with_flags({
                "-fwrapv", "-fno-wrapv",
                "-fno-strict-aliasing", "-fstrict-aliasing",
                "-fno-inline", "-finline-functions",
                "-fno-unroll-loops", "-funroll-loops",
                "-fno-vectorize", "-ftree-vectorize",
                "-fomit-frame-pointer", "-fno-omit-frame-pointer",
                "-ffast-math", "-fno-fast-math"
            }, o));
            CHECK((o.compile_flags & CF_WRAPV) == 0u);
            CHECK((o.compile_flags & CF_NO_STRICT_ALIASING) == 0u);
            CHECK((o.compile_flags & CF_NO_INLINE) == 0u);
            CHECK((o.compile_flags & CF_NO_UNROLL_LOOPS) == 0u);
            CHECK((o.compile_flags & CF_NO_VECTORIZE) == 0u);
            CHECK((o.compile_flags & CF_OMIT_FRAME_PTR) == 0u);
            CHECK((o.compile_flags & CF_FAST_MATH) == 0u);
        }
        {
            CliOpts o;
            CHECK(parse_with_flags({"-fno-inline", "-finline", "-fno-tree-vectorize", "-fvectorize"}, o));
            CHECK((o.compile_flags & CF_NO_INLINE) == 0u);
            CHECK((o.compile_flags & CF_NO_VECTORIZE) == 0u);
        }
    }
    return 0;
}

static int test_ir_verifier() {
    static_assert(sizeof(IrOp) == 16, "IrOp must remain 16 bytes");
    CHECK(strcmp(ir_opcode_name(IR_NOP), "IR_NOP") == 0);
    CHECK(strcmp(ir_opcode_name(IR_JMP), "IR_JMP") == 0);
    CHECK(strcmp(ir_opcode_name(IR_RAW_BYTES), "IR_RAW_BYTES") == 0);
    CHECK(strcmp(ir_opcode_name(IR_MFENCE), "IR_MFENCE") == 0);
    CHECK(strcmp(ir_opcode_name(IR_XCHG_MR), "IR_XCHG_MR") == 0);
    CHECK(strcmp(ir_opcode_name(IR_LOCK_XADD_MR), "IR_LOCK_XADD_MR") == 0);
    CHECK(strcmp(ir_opcode_name(IR_LOCK_CMPXCHG_MR), "IR_LOCK_CMPXCHG_MR") == 0);
    CHECK(strcmp(ir_opcode_name(IR_LEA_TLS), "IR_LEA_TLS") == 0);
    CHECK(strcmp(ir_opcode_name(IR_IMUL64), "IR_IMUL64") == 0);
    CHECK(strcmp(ir_opcode_name(IR_IMUL_RRI32), "IR_IMUL_RRI32") == 0);
    CHECK(strcmp(ir_opcode_name(IR_SHL_I32), "IR_SHL_I32") == 0);
    CHECK(strcmp(ir_opcode_name(IR_SHR_I32), "IR_SHR_I32") == 0);
    CHECK(strcmp(ir_opcode_name(IR_SAR_I32), "IR_SAR_I32") == 0);
    CHECK(strcmp(ir_opcode_name(IR_ROL_I64), "IR_ROL_I64") == 0);
    CHECK(strcmp(ir_opcode_name(IR_ROR_I64), "IR_ROR_I64") == 0);
    CHECK(strcmp(ir_opcode_name(IR_ROL_I32), "IR_ROL_I32") == 0);
    CHECK(strcmp(ir_opcode_name(IR_ROR_I32), "IR_ROR_I32") == 0);
    CHECK(strcmp(ir_opcode_name(IR_ROL_CL64), "IR_ROL_CL64") == 0);
    CHECK(strcmp(ir_opcode_name(IR_ROR_CL64), "IR_ROR_CL64") == 0);
    CHECK(strcmp(ir_opcode_name(IR_ROL_CL32), "IR_ROL_CL32") == 0);
    CHECK(strcmp(ir_opcode_name(IR_ROR_CL32), "IR_ROR_CL32") == 0);
    CHECK(strcmp(ir_opcode_name(IR_CMOVCC64), "IR_CMOVCC64") == 0);
    CHECK(strcmp(ir_opcode_name(IR_CMOVCC32), "IR_CMOVCC32") == 0);
    CHECK(strcmp(ir_opcode_name(IR_LEA_SIB), "IR_LEA_SIB") == 0);
    CHECK(strcmp(ir_opcode_name(IR_VZEROUPPER), "IR_VZEROUPPER") == 0);
    CHECK(strcmp(ir_opcode_name(IR_VFMADD231PD), "IR_VFMADD231PD") == 0);
    CHECK(strcmp(ir_opcode_name(IR_JTABLE_JMP), "IR_JTABLE_JMP") == 0);
    CHECK(strcmp(ir_opcode_name(IR_JTABLE_TARGET), "IR_JTABLE_TARGET") == 0);
    CHECK(strcmp(ir_opcode_name((uint8_t)(IR_JTABLE_TARGET + 1)), "IR_UNKNOWN") == 0);
    CHECK(strcmp(ir_opcode_name(255), "IR_UNKNOWN") == 0);

    std::vector<IrOp> ops(4);
    memset(ops.data(), 0, sizeof(IrOp) * ops.size());
    ops[0] = {IR_MOV_RI32, 0, 0, 0, 0, 42};
    ops[1] = {IR_RAW_BYTES, 1, 0, 0, 0, 0x90};
    ops[2] = {IR_JCC, CC_E, 0, 0, 0, 3}; // strict in-bounds branch target (< ir_len)
    ops[3] = {IR_RET, 0, 0, 0, 0, 0};

    IrFuncMeta meta{10, 4, 0, 0};
    std::string err;
    CHECK(verify_ir_function("good_fn", meta, 100, ops.data(), err));

    // OOB arena range
    IrFuncMeta bad_meta{98, 4, 0, 0};
    CHECK(!verify_ir_function("oob_fn", bad_meta, 100, ops.data(), err));
    CHECK(!err.empty());

    // Invalid opcode (IR_JTABLE_TARGET is the max valid opcode)
    auto bad_ops = ops;
    bad_ops[1].op = (uint8_t)(IR_JTABLE_TARGET + 1);
    CHECK(!verify_ir_function("bad_op_fn", meta, 100, bad_ops.data(), err));

    // Valid & invalid C11 atomic and TLS opcodes
    {
        auto c11_ops = ops;
        c11_ops[1] = {IR_MFENCE, 0, 0, 0, 0, 0};
        CHECK(verify_ir_function("good_mfence", meta, 100, c11_ops.data(), err));

        const uint8_t atomic_ops[] = {IR_XCHG_MR, IR_LOCK_XADD_MR, IR_LOCK_CMPXCHG_MR};
        const uint32_t valid_widths[] = {1u, 2u, 4u, 8u};
        const uint32_t invalid_widths[] = {0u, 3u, 5u, 16u};
        for (uint8_t aop : atomic_ops) {
            for (uint32_t w : valid_widths) {
                c11_ops[1] = {aop, 0, 5, 0, w, (uint64_t)(uint32_t)(-8)};
                CHECK(verify_ir_function("good_atomic_op", meta, 100, c11_ops.data(), err));
            }
            for (uint32_t bad_w : invalid_widths) {
                c11_ops[1] = {aop, 0, 5, 0, bad_w, 0};
                CHECK(!verify_ir_function("bad_atomic_width", meta, 100, c11_ops.data(), err));
            }
        }

        // IR_LEA_TLS: r2 = 0 (Local-Exec TPOFF32) and r2 = 1 (Initial-Exec GOTTPOFF) are valid; r2 >= 2 is invalid
        c11_ops[1] = {IR_LEA_TLS, 0, 0, 0, 0, 1};
        CHECK(verify_ir_function("good_tls_le", meta, 100, c11_ops.data(), err));
        c11_ops[1] = {IR_LEA_TLS, 0, 1, 0, 0, 1};
        CHECK(verify_ir_function("good_tls_ie", meta, 100, c11_ops.data(), err));
        c11_ops[1] = {IR_LEA_TLS, 0, 2, 0, 0, 1};
        CHECK(!verify_ir_function("bad_tls_model_2", meta, 100, c11_ops.data(), err));
        c11_ops[1] = {IR_LEA_TLS, 0, 255, 0, 0, 1};
        CHECK(!verify_ir_function("bad_tls_model_255", meta, 100, c11_ops.data(), err));
    }

    // Invalid IR_RAW_BYTES length (0 and 9)
    bad_ops = ops;
    bad_ops[1].r1 = 0;
    CHECK(!verify_ir_function("bad_raw0", meta, 100, bad_ops.data(), err));
    bad_ops[1].r1 = 9;
    CHECK(!verify_ir_function("bad_raw9", meta, 100, bad_ops.data(), err));

    // Strict OOB jump targets: tgt == ir_len, tgt > ir_len, and unpatched UINT32_MAX
    // for IR_JMP, IR_JCC, and IR_LEA(r2=255 computed-goto label address)
    for (uint64_t bad_tgt : {(uint64_t)meta.ir_len, (uint64_t)(meta.ir_len + 1u), (uint64_t)UINT32_MAX, (uint64_t)(1ULL << 32)}) {
        bad_ops = ops;
        bad_ops[2] = {IR_JMP, 0, 0, 0, 0, bad_tgt};
        CHECK(!verify_ir_function("bad_jmp_tgt", meta, 100, bad_ops.data(), err));

        bad_ops[2] = {IR_JCC, CC_NE, 0, 0, 0, bad_tgt};
        CHECK(!verify_ir_function("bad_jcc_tgt", meta, 100, bad_ops.data(), err));

        bad_ops[2] = {IR_LEA, RAX, 255u, 0, 0, bad_tgt};
        CHECK(!verify_ir_function("bad_lea_lbl_tgt", meta, 100, bad_ops.data(), err));
    }
    // Positive IR_LEA(r2=255) computed-goto label address with tgt < ir_len
    {
        auto ok_ops = ops;
        ok_ops[2] = {IR_LEA, RAX, 255u, 0, 0, 3};
        CHECK(verify_ir_function("good_lea_lbl", meta, 100, ok_ops.data(), err));
    }

    // Condition code bounds (< 16) for IR_JCC and IR_SETCC
    {
        auto cc_ops = ops;
        cc_ops[2] = {IR_JCC, 15u, 0, 0, 0, 3};
        CHECK(verify_ir_function("good_jcc_cc15", meta, 100, cc_ops.data(), err));
        cc_ops[2] = {IR_JCC, 16u, 0, 0, 0, 3};
        CHECK(!verify_ir_function("bad_jcc_cc16", meta, 100, cc_ops.data(), err));

        cc_ops[2] = {IR_SETCC, 15u, RAX, 0, 0, 0};
        CHECK(verify_ir_function("good_setcc_15", meta, 100, cc_ops.data(), err));
        cc_ops[2] = {IR_SETCC, 16u, RAX, 0, 0, 0};
        CHECK(!verify_ir_function("bad_setcc_cc16", meta, 100, cc_ops.data(), err));
        cc_ops[2] = {IR_SETCC, CC_E, 16u, 0, 0, 0};
        CHECK(!verify_ir_function("bad_setcc_gp16", meta, 100, cc_ops.data(), err));
    }

    // GP & XMM register index bounds (< 16) + IR_PROLOGUE_SUB_RSP 16B frame alignment
    {
        std::vector<IrOp> fn_ops = {
            {IR_PUSH, RBP, 0, 0, 0, 0},
            {IR_MOV_RR64, RBP, RSP, 0, 0, 0},
            {IR_PROLOGUE_SUB_RSP, RSP, 0, 0, 0, 32},
            {IR_ADDSD, XMM0, XMM15, 0, 0, 0},
            {IR_CVTTSD2SI64, RAX, XMM15, 0, 0, 0},
            {IR_LEAVE, 0, 0, 0, 0, 0},
            {IR_RET, 0, 0, 0, 0, 0}
        };
        IrFuncMeta fn_meta{0, (uint32_t)fn_ops.size(), 0, 0};
        CHECK(verify_ir_function("good_gp_xmm_fn", fn_meta, 64, fn_ops.data(), err));

        // Unaligned IR_PROLOGUE_SUB_RSP frame size (24 is not multiple of 16)
        auto b = fn_ops;
        b[2].imm = 24;
        CHECK(!verify_ir_function("bad_prologue_align", fn_meta, 64, b.data(), err));

        // Invalid GP register (>= 16)
        b = fn_ops;
        b[1] = {IR_MOV_RR64, 16u, RSP, 0, 0, 0};
        CHECK(!verify_ir_function("bad_gp_dst16", fn_meta, 64, b.data(), err));
        b = fn_ops;
        b[1] = {IR_MOV_RR64, RBP, 17u, 0, 0, 0};
        CHECK(!verify_ir_function("bad_gp_src17", fn_meta, 64, b.data(), err));
        b = fn_ops;
        b[1] = {IR_LEA, RAX, 16u, 0, 0, 0};
        CHECK(!verify_ir_function("bad_lea_base16", fn_meta, 64, b.data(), err));

        // Invalid XMM register (>= 16)
        b = fn_ops;
        b[3] = {IR_ADDSD, 16u, XMM1, 0, 0, 0};
        CHECK(!verify_ir_function("bad_xmm_dst16", fn_meta, 64, b.data(), err));
        b = fn_ops;
        b[3] = {IR_ADDSD, XMM0, 20u, 0, 0, 0};
        CHECK(!verify_ir_function("bad_xmm_src20", fn_meta, 64, b.data(), err));
        b = fn_ops;
        b[4] = {IR_CVTSI2SD64, 16u, RAX, 0, 0, 0};
        CHECK(!verify_ir_function("bad_cvtsi2sd_xmm16", fn_meta, 64, b.data(), err));
        b = fn_ops;
        b[4] = {IR_CVTTSD2SI64, RAX, 16u, 0, 0, 0};
        CHECK(!verify_ir_function("bad_cvttsd2si_xmm16", fn_meta, 64, b.data(), err));
    }

    // Callee-saved register clobber invariants (used_callee_mask & callee_save_base)
    {
        static const uint8_t CALLEE_REGS[5] = {RBX, R12, R13, R14, R15};
        std::vector<IrOp> cs_ops = {
            {IR_PUSH, RBP, 0, 0, 0, 0},
            {IR_MOV_RR64, RBP, RSP, 0, 0, 0},
            {IR_PROLOGUE_SUB_RSP, RSP, 0, 0, 0, 48},
            {IR_MOV_RI64, RBX, 0, 0, 0, 1},
            {IR_ADD_RI64, R12, 0, 0, 0, 2},
            {IR_MOV_RR64, R13, RAX, 0, 0, 0},
            {IR_SETCC, CC_E, R14, 0, 0, 0},
            {IR_CVTTSD2SI64, R15, XMM0, 0, 0, 0},
            {IR_LEAVE, 0, 0, 0, 0, 0},
            {IR_RET, 0, 0, 0, 0, 0}
        };
        IrFuncMeta ok_cs_meta{0, (uint32_t)cs_ops.size(), 0x1Fu, -16};
        CHECK(verify_ir_function("good_all_callee_saved", ok_cs_meta, 64, cs_ops.data(), err));

        // Non-zero upper bits in used_callee_mask (e.g. 0x20, 0x80) must be rejected
        IrFuncMeta bad_upper_mask{0, (uint32_t)cs_ops.size(), 0x20u, -16};
        CHECK(!verify_ir_function("bad_callee_mask_0x20", bad_upper_mask, 64, cs_ops.data(), err));
        IrFuncMeta bad_upper_mask2{0, (uint32_t)cs_ops.size(), 0x3Fu, -16};
        CHECK(!verify_ir_function("bad_callee_mask_0x3f", bad_upper_mask2, 64, cs_ops.data(), err));

        // Invalid callee_save_base >= 0 (or > -8) when used_callee_mask != 0 must be rejected
        for (int32_t bad_base : {0, 8, -4}) {
            IrFuncMeta bad_base_meta{0, (uint32_t)cs_ops.size(), 0x01u, bad_base};
            std::vector<IrOp> min_ops = {
                {IR_MOV_RI64, RBX, 0, 0, 0, 7},
                {IR_RET, 0, 0, 0, 0, 0}
            };
            bad_base_meta.ir_len = (uint32_t)min_ops.size();
            CHECK(!verify_ir_function("bad_callee_save_base", bad_base_meta, 64, min_ops.data(), err));
        }

        // Unrecorded write to EACH of RBX, R12, R13, R14, R15 when its bit is missing from used_callee_mask
        for (int r = 0; r < 5; r++) {
            uint8_t mask_missing_r = (uint8_t)(0x1Fu & ~(1u << r));
            IrFuncMeta missing_bit_meta{0, (uint32_t)cs_ops.size(), mask_missing_r, -16};
            CHECK(!verify_ir_function("bad_unrecorded_callee_write", missing_bit_meta, 64, cs_ops.data(), err));

            // Also test single-op write with mask == 0
            std::vector<IrOp> one_write = {
                {IR_MOV_RI64, CALLEE_REGS[r], 0, 0, 0, 99},
                {IR_RET, 0, 0, 0, 0, 0}
            };
            IrFuncMeta zero_mask_meta{0, (uint32_t)one_write.size(), 0u, 0};
            CHECK(!verify_ir_function("bad_zero_mask_callee_write", zero_mask_meta, 64, one_write.data(), err));
        }

        // Read-only use of callee-saved register (e.g. CMP_RI64 RBX, 0 or MOV_MR64 RBP, -8, RBX) is NOT a clobber
        {
            std::vector<IrOp> ro_ops = {
                {IR_CMP_RI64, RBX, 0, 0, 0, 0},
                {IR_MOV_MR64, RBP, R12, 0, 0, (uint64_t)(int64_t)(-8)},
                {IR_RET, 0, 0, 0, 0, 0}
            };
            IrFuncMeta ro_meta{0, (uint32_t)ro_ops.size(), 0u, 0};
            CHECK(verify_ir_function("good_readonly_callee", ro_meta, 64, ro_ops.data(), err));
        }
    }

    // Extended -O2/-O3 ISA opcodes positive & negative verifier tests
    {
        auto check_single = [&](const IrOp& test_op, uint8_t callee_mask = 0u) -> bool {
            std::vector<IrOp> fn = {test_op, {IR_RET, 0, 0, 0, 0, 0}};
            IrFuncMeta m{0, 2, callee_mask, callee_mask ? -16 : 0};
            return verify_ir_function("o2_isa_verify", m, 16, fn.data(), err);
        };

        // 1. IR_IMUL64: r1 < 16 (reads r1, writes RAX:RDX -> callee-saved r1 needs NO mask bit)
        CHECK(check_single({IR_IMUL64, RCX, 0, 0, 0, 0}));
        CHECK(check_single({IR_IMUL64, RBX, 0, 0, 0, 0}, 0u));
        CHECK(check_single({IR_IMUL64, R15, 0, 0, 0, 0}, 0u));
        CHECK(!check_single({IR_IMUL64, 16u, 0, 0, 0, 0}));
        CHECK(!check_single({IR_IMUL64, 255u, 0, 0, 0, 0}));

        // 2. IR_IMUL_RRI32: r1 < 16 (written), r2 < 16, imm in [INT32_MIN, INT32_MAX]
        CHECK(check_single({IR_IMUL_RRI32, RAX, R12, 0, 0, (uint64_t)(int64_t)(-128)}));
        CHECK(check_single({IR_IMUL_RRI32, R8, R9, 0, 0, (uint64_t)(int64_t)INT32_MIN}));
        CHECK(check_single({IR_IMUL_RRI32, R8, R9, 0, 0, (uint64_t)(int64_t)INT32_MAX}));
        CHECK(check_single({IR_IMUL_RRI32, R12, RAX, 0, 0, 7}, 1u << 1));
        CHECK(!check_single({IR_IMUL_RRI32, R12, RAX, 0, 0, 7}, 0u));
        CHECK(!check_single({IR_IMUL_RRI32, 16u, RAX, 0, 0, 7}));
        CHECK(!check_single({IR_IMUL_RRI32, RAX, 16u, 0, 0, 7}));
        CHECK(!check_single({IR_IMUL_RRI32, RAX, RCX, 0, 0, (uint64_t)((int64_t)INT32_MAX + 1LL)}));
        CHECK(!check_single({IR_IMUL_RRI32, RAX, RCX, 0, 0, (uint64_t)((int64_t)INT32_MIN - 1LL)}));

        // 3. 32-bit immediate shifts & rotates (< 32)
        for (uint8_t op32 : {IR_SHL_I32, IR_SHR_I32, IR_SAR_I32, IR_ROL_I32, IR_ROR_I32}) {
            CHECK(check_single({op32, RAX, 0u, 0, 0, 0}));
            CHECK(check_single({op32, R11, 31u, 0, 0, 0}));
            CHECK(check_single({op32, R13, 15u, 0, 0, 0}, 1u << 2));
            CHECK(!check_single({op32, R13, 15u, 0, 0, 0}, 0u));
            CHECK(!check_single({op32, 16u, 1u, 0, 0, 0}));
            CHECK(!check_single({op32, RAX, 32u, 0, 0, 0}));
            CHECK(!check_single({op32, RAX, 63u, 0, 0, 0}));
        }

        // 4. 64-bit immediate rotates (< 64)
        for (uint8_t op64 : {IR_ROL_I64, IR_ROR_I64}) {
            CHECK(check_single({op64, RAX, 0u, 0, 0, 0}));
            CHECK(check_single({op64, R10, 32u, 0, 0, 0}));
            CHECK(check_single({op64, R10, 63u, 0, 0, 0}));
            CHECK(check_single({op64, R14, 7u, 0, 0, 0}, 1u << 3));
            CHECK(!check_single({op64, R14, 7u, 0, 0, 0}, 0u));
            CHECK(!check_single({op64, 16u, 7u, 0, 0, 0}));
            CHECK(!check_single({op64, RAX, 64u, 0, 0, 0}));
        }

        // 5. %cl variable rotates
        for (uint8_t opcl : {IR_ROL_CL64, IR_ROR_CL64, IR_ROL_CL32, IR_ROR_CL32}) {
            CHECK(check_single({opcl, RAX, 0, 0, 0, 0}));
            CHECK(check_single({opcl, R15, 0, 0, 0, 0}, 1u << 4));
            CHECK(!check_single({opcl, R15, 0, 0, 0, 0}, 0u));
            CHECK(!check_single({opcl, 16u, 0, 0, 0, 0}));
        }

        // 6. IR_CMOVCC64 & IR_CMOVCC32
        for (uint8_t cmop : {IR_CMOVCC64, IR_CMOVCC32}) {
            for (uint32_t cc = 0; cc < 16u; cc++) {
                CHECK(check_single({cmop, RAX, R12, 0, cc, 0}, 0u)); // reading R12 needs no mask
            }
            CHECK(check_single({cmop, RBX, RCX, 0, CC_NE, 0}, 1u << 0));
            CHECK(!check_single({cmop, RBX, RCX, 0, CC_NE, 0}, 0u));
            CHECK(!check_single({cmop, 16u, RCX, 0, CC_E, 0}));
            CHECK(!check_single({cmop, RAX, 16u, 0, CC_E, 0}));
            CHECK(!check_single({cmop, RAX, RCX, 0, 16u, 0}));
            CHECK(!check_single({cmop, RAX, RCX, 0, 0x100u, 0}));
        }

        // 7. IR_LEA_SIB
        for (uint32_t sc = 0; sc <= 3u; sc++) {
            CHECK(check_single({IR_LEA_SIB, RAX, RBP, 0, (sc << 8) | RCX, 0}));
            CHECK(check_single({IR_LEA_SIB, RAX, RSP, 0, (sc << 8) | R12, 16})); // RSP base & R12 idx valid!
            CHECK(check_single({IR_LEA_SIB, RAX, R13, 0, (sc << 8) | R15, 0}));
            CHECK(check_single({IR_LEA_SIB, RAX, 255u, 0, (sc << 8) | R12, (uint64_t)(int64_t)(-16)}));
        }
        CHECK(check_single({IR_LEA_SIB, R12, RAX, 0, (2u << 8) | RCX, 0}, 1u << 1));
        CHECK(!check_single({IR_LEA_SIB, R12, RAX, 0, (2u << 8) | RCX, 0}, 0u)); // R12 write without mask bit 1!
        CHECK(!check_single({IR_LEA_SIB, 16u, RAX, 0, (2u << 8) | RCX, 0}));
        CHECK(!check_single({IR_LEA_SIB, RAX, 16u, 0, (2u << 8) | RCX, 0}));
        CHECK(!check_single({IR_LEA_SIB, RAX, 254u, 0, (2u << 8) | RCX, 0}));
        CHECK(!check_single({IR_LEA_SIB, RAX, RBP, 0, (2u << 8) | RSP, 0}));  // idx == RSP illegal in x86-64 SIB!
        CHECK(!check_single({IR_LEA_SIB, RAX, 255u, 0, (2u << 8) | RSP, 0})); // idx == RSP illegal with no-base too!
        CHECK(!check_single({IR_LEA_SIB, RAX, RBP, 0, (2u << 8) | 16u, 0}));  // idx >= 16
        CHECK(!check_single({IR_LEA_SIB, RAX, RBP, 0, (4u << 8) | RCX, 0}));  // scale_shift == 4 (> 3)
        CHECK(!check_single({IR_LEA_SIB, RAX, RBP, 0, (1u << 16) | (2u << 8) | RCX, 0})); // upper aux bits set
    }
    return 0;
}

static int test_elf_verifier() {
    using namespace host_mini_asm;
    MiniElfBuilder elf;
    uint32_t text_idx = elf.get_or_add_sec(".text", elf64::SHF_ALLOC | elf64::SHF_EXECINSTR, 16);
    HostX64Enc enc(elf.secs[text_idx].data, elf.secs[text_idx].relocs);
    MiniFuncAsmCtx fctx;
    const char* snippet =
        "pushq %rbp\n"
        "movq %rsp, %rbp\n"
        "call ext_helper\n"
        "popq %rbp\n"
        "ret\n";
    CHECK(match_or_emit_inline_asm(snippet, true, text_idx, &enc, &elf, &fctx));
    elf.define_func_sym("caller_fn", LINK_EXTERN, 0, text_idx, 0, elf.secs[text_idx].data.size());

    std::vector<uint8_t> valid_obj;
    elf.emit_elf(valid_obj);

    std::string err;
    CHECK(verify_elf64_obj(valid_obj.data(), valid_obj.size(), err));

    // 1. Corrupted magic
    {
        auto bad = valid_obj;
        bad[0] = 0x00;
        CHECK(!verify_elf64_obj(bad.data(), bad.size(), err));
    }

    // 2. Truncated section (shrink buffer below section header table / section end)
    {
        auto bad = valid_obj;
        bad.resize(sizeof(elf64::Ehdr) + 4);
        CHECK(!verify_elf64_obj(bad.data(), bad.size(), err));
    }
    {
        auto bad = valid_obj;
        auto* eh = reinterpret_cast<elf64::Ehdr*>(bad.data());
        auto* sh = reinterpret_cast<elf64::Shdr*>(bad.data() + eh->e_shoff);
        sh[1].sh_size = bad.size() + 4096;
        CHECK(!verify_elf64_obj(bad.data(), bad.size(), err));
    }

    // 3. OOB symbol st_name
    {
        auto bad = valid_obj;
        auto* eh = reinterpret_cast<elf64::Ehdr*>(bad.data());
        auto* sh = reinterpret_cast<elf64::Shdr*>(bad.data() + eh->e_shoff);
        bool mutated = false;
        for (uint16_t i = 0; i < eh->e_shnum; i++) {
            if (sh[i].sh_type == elf64::SHT_SYMTAB && sh[i].sh_size >= sizeof(elf64::Sym) * 2) {
                auto* syms = reinterpret_cast<elf64::Sym*>(bad.data() + sh[i].sh_offset);
                syms[1].st_name = 0x00FFFFFFu;
                mutated = true;
                break;
            }
        }
        CHECK(mutated);
        CHECK(!verify_elf64_obj(bad.data(), bad.size(), err));
    }

    // 4. OOB relocation symbol index
    {
        auto bad = valid_obj;
        auto* eh = reinterpret_cast<elf64::Ehdr*>(bad.data());
        auto* sh = reinterpret_cast<elf64::Shdr*>(bad.data() + eh->e_shoff);
        bool mutated = false;
        for (uint16_t i = 0; i < eh->e_shnum; i++) {
            if (sh[i].sh_type == elf64::SHT_RELA && sh[i].sh_size >= sizeof(elf64::Rela)) {
                auto* relas = reinterpret_cast<elf64::Rela*>(bad.data() + sh[i].sh_offset);
                relas[0].r_info = (9999ULL << 32) | (relas[0].r_info & 0xFFFFFFFFULL);
                mutated = true;
                break;
            }
        }
        CHECK(mutated);
        CHECK(!verify_elf64_obj(bad.data(), bad.size(), err));
    }

    return 0;
}

static int test_linker_cli_parser() {
    auto parse_args = [](std::initializer_list<const char*> args_list, CliOpts& out) -> bool {
        std::vector<char*> av;
        av.push_back(const_cast<char*>("gpucc"));
        for (const char* s : args_list) av.push_back(const_cast<char*>(s));
        return parse_cli_opts((int)av.size(), av.data(), out);
    };

    // 1. Link-only invocation (0 .c inputs!) must succeed
    {
        CliOpts o;
        CHECK(parse_args({"a.o", "b.o", "libfoo.a", "-T", "/src/linux/arch/x86/kernel/vmlinux.lds",
                          "-e", "startup_64", "-nostdlib", "-static", "-no-pie",
                          "--gpu-kallsyms", "--gpu-sorttable",
                          "--emit-bzimage", "arch/x86/boot/bzImage",
                          "-o", "vmlinux"}, o));
        CHECK(o.inputs.empty());
        CHECK(o.link_inputs.size() == 3);
        CHECK(o.link_items.size() == 3);
        CHECK(o.link_items[0].kind == LinkInputKind::ObjectFile && o.link_items[0].value == "a.o");
        CHECK(o.link_items[1].kind == LinkInputKind::ObjectFile && o.link_items[1].value == "b.o");
        CHECK(o.link_items[2].kind == LinkInputKind::ArchiveFile && o.link_items[2].value == "libfoo.a");
        CHECK(o.linker_script == "/src/linux/arch/x86/kernel/vmlinux.lds");
        CHECK(o.entry_symbol == "startup_64");
        CHECK(o.nostdlib && o.is_static && o.no_pie);
        CHECK(o.use_gpu_ld && !o.force_host_ld);
        CHECK(o.gpu_kallsyms && o.gpu_sorttable);
        CHECK(o.emit_bzimage == "arch/x86/boot/bzImage");
        CHECK(o.out_file == "vmlinux");
    }

    // 2. Flag-only invocation with no inputs must still return false
    {
        CliOpts o;
        CHECK(!parse_args({"-static", "-nostdlib", "-L/usr/lib"}, o));
    }

    // 3. -Wl,<comma-separated> unpacking & positional --whole-archive / --start-group ordering
    {
        CliOpts o;
        CHECK(parse_args({
            "main.c",
            "-Wl,--whole-archive,non_c_asm.a,--no-whole-archive",
            "-Wl,-T,vmlinux.lds,-e,_start,-z,noexecstack,-z,max-page-size=0x200000",
            "-Wl,--build-id=sha1,--orphan-handling=warn,--no-warn-rwx-segments,--no-dynamic-linker,-m,elf_x86_64",
            "-Wl,--start-group", "liba.a", "libb.a", "-Wl,--end-group",
            "-L/opt/lib", "-lm", "libfoo.so.6",
            "--exclude-archive-objs", "cmdline.o,misc.o",
            "-o", "out_bin"
        }, o));

        CHECK(o.inputs.size() == 1 && o.inputs[0] == "main.c");
        CHECK(o.linker_script == "vmlinux.lds");
        CHECK(o.entry_symbol == "_start");
        CHECK(o.z_options.size() == 2 && o.z_options[0] == "noexecstack" && o.z_options[1] == "max-page-size=0x200000");
        CHECK(o.build_id == "sha1");
        CHECK(o.orphan_handling == "warn");
        CHECK(o.no_warn_rwx_segments && o.no_dynamic_linker);
        CHECK(o.ld_emulation == "elf_x86_64");
        CHECK(o.lib_dirs.size() == 1 && o.lib_dirs[0] == "/opt/lib");
        CHECK(o.exclude_archive_objs.size() == 1 && o.exclude_archive_objs[0] == "cmdline.o,misc.o");

        // Verify exact positional link_items sequence:
        // [0] CompiledTu(main.c)
        // [1] WholeArchive
        // [2] ArchiveFile(non_c_asm.a, whole_archive=true)
        // [3] NoWholeArchive
        // [4] StartGroup
        // [5] ArchiveFile(liba.a, in_group=true)
        // [6] ArchiveFile(libb.a, in_group=true)
        // [7] EndGroup
        // [8] LibraryFlag(m)
        // [9] SharedLib(libfoo.so.6)
        CHECK(o.link_items.size() == 10);
        CHECK(o.link_items[0].kind == LinkInputKind::CompiledTu && o.link_items[0].tu_index == 0);
        CHECK(o.link_items[1].kind == LinkInputKind::WholeArchive);
        CHECK(o.link_items[2].kind == LinkInputKind::ArchiveFile && o.link_items[2].value == "non_c_asm.a" && o.link_items[2].whole_archive);
        CHECK(o.link_items[3].kind == LinkInputKind::NoWholeArchive);
        CHECK(o.link_items[4].kind == LinkInputKind::StartGroup);
        CHECK(o.link_items[5].kind == LinkInputKind::ArchiveFile && o.link_items[5].value == "liba.a" && o.link_items[5].in_group && !o.link_items[5].whole_archive);
        CHECK(o.link_items[6].kind == LinkInputKind::ArchiveFile && o.link_items[6].value == "libb.a" && o.link_items[6].in_group);
        CHECK(o.link_items[7].kind == LinkInputKind::EndGroup);
        CHECK(o.link_items[8].kind == LinkInputKind::LibraryFlag && o.link_items[8].value == "m" && !o.link_items[8].in_group);
        CHECK(o.link_items[9].kind == LinkInputKind::SharedLib && o.link_items[9].value == "libfoo.so.6");
    }

    // 4. Short group aliases -( and -), --host-ld, --gpu-ld, -shared, -r, -m elf_i386
    {
        CliOpts o;
        CHECK(parse_args({"-(", "x.a", "y.a", "-)", "--host-ld", "-shared", "-r", "-m", "elf_i386", "-o", "libx.so"}, o));
        CHECK(o.force_host_ld && !o.use_gpu_ld);
        CHECK(o.is_shared && o.is_relocatable);
        CHECK(o.ld_emulation == "elf_i386");
        CHECK(o.link_items.size() == 4);
        CHECK(o.link_items[0].kind == LinkInputKind::StartGroup);
        CHECK(o.link_items[1].kind == LinkInputKind::ArchiveFile && o.link_items[1].in_group);
        CHECK(o.link_items[2].kind == LinkInputKind::ArchiveFile && o.link_items[2].in_group);
        CHECK(o.link_items[3].kind == LinkInputKind::EndGroup);
    }

    return 0;
}

static int test_ar_reader_normal_and_thin() {
    using namespace host_mini_asm;
    std::string tmp_dir = "/tmp/gpucc_test_ar_reader_" + std::to_string(getpid());
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir + "/sub/dir", ec);

    auto emit_obj = [](const std::string& path, const char* fn_name, uint8_t ret_val) -> bool {
        MiniElfBuilder elf;
        uint32_t text_idx = elf.get_or_add_sec(".text", elf64::SHF_ALLOC | elf64::SHF_EXECINSTR, 16);
        HostX64Enc enc(elf.secs[text_idx].data, elf.secs[text_idx].relocs);
        enc.mov_ri64(RAX, ret_val);
        enc.ret();
        elf.define_func_sym(fn_name, LINK_GLOBAL, 0, text_idx, 0, elf.secs[text_idx].data.size());
        std::vector<uint8_t> obj;
        elf.emit_elf(obj);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(obj.data()), (std::streamsize)obj.size());
        return ofs.good();
    };

    std::string obj1 = tmp_dir + "/sub/dir/long_member_name_alpha.o";
    std::string obj2 = tmp_dir + "/beta.o";
    CHECK(emit_obj(obj1, "alpha_sym", 11));
    CHECK(emit_obj(obj2, "beta_sym", 22));

    std::string norm_a = tmp_dir + "/normal.a";
    std::string thin_a = tmp_dir + "/thin.a";
    std::string cmd_norm = "cd \"" + tmp_dir + "\" && ar rcs normal.a sub/dir/long_member_name_alpha.o beta.o";
    std::string cmd_thin = "cd \"" + tmp_dir + "\" && ar rcsT thin.a sub/dir/long_member_name_alpha.o beta.o";
    CHECK(system(cmd_norm.c_str()) == 0);
    CHECK(system(cmd_thin.c_str()) == 0);

    // Normal archive
    {
        std::vector<uint8_t> raw;
        CHECK(host_elf::read_whole_file(norm_a, raw));
        CHECK(host_elf::is_gnu_archive_magic(raw.data(), raw.size()));
        CHECK(!host_elf::is_gnu_thin_archive_magic(raw.data(), raw.size()));
        host_elf::ParsedArchive pa;
        std::string err;
        CHECK(host_elf::parse_gnu_archive(raw.data(), raw.size(), norm_a, pa, &err));
        CHECK(!pa.is_thin);
        CHECK(pa.members.size() == 2);
        CHECK(pa.members[0].basename == "long_member_name_alpha.o");
        CHECK(pa.members[1].basename == "beta.o");
        CHECK(host_elf::is_elf64_magic(raw.data() + pa.members[0].data_offset, pa.members[0].size));
        bool found_alpha = false, found_beta = false;
        for (const auto& s : pa.symtab) {
            if (s.name == "alpha_sym" && s.member_idx == 0) found_alpha = true;
            if (s.name == "beta_sym" && s.member_idx == 1) found_beta = true;
        }
        CHECK(found_alpha && found_beta);
    }

    // Thin archive
    {
        std::vector<uint8_t> raw;
        CHECK(host_elf::read_whole_file(thin_a, raw));
        CHECK(host_elf::is_gnu_archive_magic(raw.data(), raw.size()));
        CHECK(host_elf::is_gnu_thin_archive_magic(raw.data(), raw.size()));
        host_elf::ParsedArchive pa;
        std::string err;
        CHECK(host_elf::parse_gnu_archive(raw.data(), raw.size(), thin_a, pa, &err));
        CHECK(pa.is_thin);
        CHECK(pa.members.size() == 2);
        CHECK(pa.members[0].name == "sub/dir/long_member_name_alpha.o");
        CHECK(pa.members[0].basename == "long_member_name_alpha.o");
        CHECK(pa.members[1].name == "beta.o");
        std::vector<uint8_t> m0;
        CHECK(host_elf::read_whole_file(pa.members[0].resolved_path, m0));
        CHECK(host_elf::is_elf64_magic(m0.data(), m0.size()));

        // Verify FileStatSig detects mtime/size mutation immediately
        host_elf::FileStatSig sig;
        CHECK(sig.capture(pa.members[0].resolved_path));
        CHECK(sig.matches_disk());
        CHECK(emit_obj(obj1, "alpha_sym_v2", 33));
        CHECK(!sig.matches_disk());
    }

    std::filesystem::remove_all(tmp_dir, ec);
    return 0;
}

static int test_o2_x64_encoding_and_gas_serialize() {
    using namespace host_mini_asm;

    auto check_bytes = [](auto emit_fn, std::initializer_list<uint8_t> expected) -> bool {
        std::vector<uint8_t> buf;
        std::vector<MiniElfSec::PendingReloc> rels;
        HostX64Enc enc(buf, rels);
        emit_fn(enc);
        if (buf.size() != expected.size()) {
            fprintf(stderr, "Byte length mismatch: got %zu expected %zu\n", buf.size(), expected.size());
            return false;
        }
        size_t idx = 0;
        for (uint8_t eb : expected) {
            if (buf[idx] != eb) {
                fprintf(stderr, "Byte[%zu] mismatch: got 0x%02x expected 0x%02x\n", idx, buf[idx], eb);
                return false;
            }
            idx++;
        }
        return true;
    };

    // 1. imul64 & imul_rri32
    CHECK(check_bytes([](HostX64Enc& e) { e.imul64(RCX); }, {0x48, 0xF7, 0xE9}));
    CHECK(check_bytes([](HostX64Enc& e) { e.imul64(R15); }, {0x49, 0xF7, 0xEF}));
    CHECK(check_bytes([](HostX64Enc& e) { e.imul_rri32(RAX, RCX, 7); }, {0x6B, 0xC1, 0x07}));
    CHECK(check_bytes([](HostX64Enc& e) { e.imul_rri32(RAX, RCX, -128); }, {0x6B, 0xC1, 0x80}));
    CHECK(check_bytes([](HostX64Enc& e) { e.imul_rri32(RAX, RCX, 127); }, {0x6B, 0xC1, 0x7F}));
    CHECK(check_bytes([](HostX64Enc& e) { e.imul_rri32(RAX, RCX, 128); }, {0x69, 0xC1, 0x80, 0x00, 0x00, 0x00}));
    CHECK(check_bytes([](HostX64Enc& e) { e.imul_rri32(RAX, RCX, -129); }, {0x69, 0xC1, 0x7F, 0xFF, 0xFF, 0xFF}));
    CHECK(check_bytes([](HostX64Enc& e) { e.imul_rri32(R8, R9, -128); }, {0x45, 0x6B, 0xC1, 0x80}));
    CHECK(check_bytes([](HostX64Enc& e) { e.imul_rri32(R15, R12, 1000); }, {0x45, 0x69, 0xFC, 0xE8, 0x03, 0x00, 0x00}));

    // 2. 32-bit immediate shifts
    CHECK(check_bytes([](HostX64Enc& e) { e.shl_i32(RAX, 1); }, {0xC1, 0xE0, 0x01}));
    CHECK(check_bytes([](HostX64Enc& e) { e.shl_i32(RAX, 5); }, {0xC1, 0xE0, 0x05}));
    CHECK(check_bytes([](HostX64Enc& e) { e.shr_i32(R8, 31); }, {0x41, 0xC1, 0xE8, 0x1F}));
    CHECK(check_bytes([](HostX64Enc& e) { e.sar_i32(R15, 15); }, {0x41, 0xC1, 0xFF, 0x0F}));

    // 3. 32-bit & 64-bit rotates (immediate & %cl)
    CHECK(check_bytes([](HostX64Enc& e) { e.rol_i64(RAX, 1); }, {0x48, 0xC1, 0xC0, 0x01}));
    CHECK(check_bytes([](HostX64Enc& e) { e.rol_i64(RAX, 7); }, {0x48, 0xC1, 0xC0, 0x07}));
    CHECK(check_bytes([](HostX64Enc& e) { e.ror_i64(R13, 63); }, {0x49, 0xC1, 0xCD, 0x3F}));
    CHECK(check_bytes([](HostX64Enc& e) { e.rol_i32(RCX, 3); }, {0xC1, 0xC1, 0x03}));
    CHECK(check_bytes([](HostX64Enc& e) { e.ror_i32(R14, 31); }, {0x41, 0xC1, 0xCE, 0x1F}));
    CHECK(check_bytes([](HostX64Enc& e) { e.rol_cl64(RAX); }, {0x48, 0xD3, 0xC0}));
    CHECK(check_bytes([](HostX64Enc& e) { e.ror_cl64(R12); }, {0x49, 0xD3, 0xCC}));
    CHECK(check_bytes([](HostX64Enc& e) { e.rol_cl32(RDX); }, {0xD3, 0xC2}));
    CHECK(check_bytes([](HostX64Enc& e) { e.ror_cl32(R11); }, {0x41, 0xD3, 0xCB}));

    // 4. cmovcc64 & cmovcc32 (REX.W / REX.R / REX.B combinations)
    CHECK(check_bytes([](HostX64Enc& e) { e.cmovcc64(CC_E, RAX, RCX); }, {0x48, 0x0F, 0x44, 0xC1}));
    CHECK(check_bytes([](HostX64Enc& e) { e.cmovcc64(CC_E, R12, R9); }, {0x4D, 0x0F, 0x44, 0xE1}));
    CHECK(check_bytes([](HostX64Enc& e) { e.cmovcc64(CC_NE, R8, RAX); }, {0x4C, 0x0F, 0x45, 0xC0}));
    CHECK(check_bytes([](HostX64Enc& e) { e.cmovcc64(CC_G, RAX, R15); }, {0x49, 0x0F, 0x4F, 0xC7}));
    CHECK(check_bytes([](HostX64Enc& e) { e.cmovcc32(CC_L, RAX, RCX); }, {0x0F, 0x4C, 0xC1}));
    CHECK(check_bytes([](HostX64Enc& e) { e.cmovcc32(CC_E, R8, R15); }, {0x45, 0x0F, 0x44, 0xC7}));
    CHECK(check_bytes([](HostX64Enc& e) { e.cmovcc32(CC_AE, R9, RDX); }, {0x44, 0x0F, 0x43, 0xCA}));
    CHECK(check_bytes([](HostX64Enc& e) { e.cmovcc32(CC_BE, RDX, R10); }, {0x41, 0x0F, 0x46, 0xD2}));

    // 5. lea_sib (no-base, RBP/R13 disp==0 mod=1 disp8=0, R12/RSP base mod=0, REX.R/REX.X/REX.B, disp8/disp32)
    CHECK(check_bytes([](HostX64Enc& e) { e.lea_sib(RAX, 255u, RCX, 2, 0); },
                      {0x48, 0x8D, 0x04, 0x8D, 0x00, 0x00, 0x00, 0x00}));
    CHECK(check_bytes([](HostX64Enc& e) { e.lea_sib(R15, 255u, R12, 3, -16); },
                      {0x4E, 0x8D, 0x3C, 0xE5, 0xF0, 0xFF, 0xFF, 0xFF}));
    CHECK(check_bytes([](HostX64Enc& e) { e.lea_sib(RDX, RAX, RCX, 2, 0); },
                      {0x48, 0x8D, 0x14, 0x88}));
    CHECK(check_bytes([](HostX64Enc& e) { e.lea_sib(RAX, RBP, RCX, 3, 0); },
                      {0x48, 0x8D, 0x44, 0xCD, 0x00}));
    CHECK(check_bytes([](HostX64Enc& e) { e.lea_sib(R15, R13, R12, 1, 0); },
                      {0x4F, 0x8D, 0x7C, 0x65, 0x00}));
    CHECK(check_bytes([](HostX64Enc& e) { e.lea_sib(RAX, R12, R8, 0, 0); },
                      {0x4B, 0x8D, 0x04, 0x04}));
    CHECK(check_bytes([](HostX64Enc& e) { e.lea_sib(RAX, RSP, RCX, 0, 0); },
                      {0x48, 0x8D, 0x04, 0x0C}));
    CHECK(check_bytes([](HostX64Enc& e) { e.lea_sib(RDI, RSP, RDX, 2, 16); },
                      {0x48, 0x8D, 0x7C, 0x94, 0x10}));
    CHECK(check_bytes([](HostX64Enc& e) { e.lea_sib(RAX, RBP, RCX, 2, -128); },
                      {0x48, 0x8D, 0x44, 0x8D, 0x80}));
    CHECK(check_bytes([](HostX64Enc& e) { e.lea_sib(RAX, RBP, RCX, 2, -129); },
                      {0x48, 0x8D, 0x84, 0x8D, 0x7F, 0xFF, 0xFF, 0xFF}));
    CHECK(check_bytes([](HostX64Enc& e) { e.lea_sib(RBX, RSI, RDI, 3, 0x12345); },
                      {0x48, 0x8D, 0x9C, 0xFE, 0x45, 0x23, 0x01, 0x00}));

    // 6. End-to-end byte-exact equivalence between X64EncoderBase and gas_serialize.cpp + GNU /usr/bin/as
    {
        std::vector<uint8_t> enc_bytes;
        std::vector<MiniElfSec::PendingReloc> enc_rels;
        HostX64Enc enc(enc_bytes, enc_rels);
        std::vector<IrOp> ir_ops;

        auto push_both = [&](const IrOp& op, auto fn) {
            ir_ops.push_back(op);
            fn(enc);
        };

        push_both({IR_IMUL64, RCX, 0, 0, 0, 0}, [](HostX64Enc& e) { e.imul64(RCX); });
        push_both({IR_IMUL64, R15, 0, 0, 0, 0}, [](HostX64Enc& e) { e.imul64(R15); });
        push_both({IR_IMUL_RRI32, RAX, RCX, 0, 0, 7}, [](HostX64Enc& e) { e.imul_rri32(RAX, RCX, 7); });
        push_both({IR_IMUL_RRI32, R8, R9, 0, 0, (uint64_t)(int64_t)(-128)}, [](HostX64Enc& e) { e.imul_rri32(R8, R9, -128); });
        push_both({IR_IMUL_RRI32, R15, R12, 0, 0, 1000}, [](HostX64Enc& e) { e.imul_rri32(R15, R12, 1000); });
        push_both({IR_SHL_I32, RAX, 5, 0, 0, 0}, [](HostX64Enc& e) { e.shl_i32(RAX, 5); });
        push_both({IR_SHR_I32, R8, 31, 0, 0, 0}, [](HostX64Enc& e) { e.shr_i32(R8, 31); });
        push_both({IR_SAR_I32, R15, 15, 0, 0, 0}, [](HostX64Enc& e) { e.sar_i32(R15, 15); });
        push_both({IR_ROL_I64, RAX, 7, 0, 0, 0}, [](HostX64Enc& e) { e.rol_i64(RAX, 7); });
        push_both({IR_ROR_I64, R13, 63, 0, 0, 0}, [](HostX64Enc& e) { e.ror_i64(R13, 63); });
        push_both({IR_ROL_I32, RCX, 3, 0, 0, 0}, [](HostX64Enc& e) { e.rol_i32(RCX, 3); });
        push_both({IR_ROR_I32, R14, 31, 0, 0, 0}, [](HostX64Enc& e) { e.ror_i32(R14, 31); });
        push_both({IR_ROL_CL64, RAX, 0, 0, 0, 0}, [](HostX64Enc& e) { e.rol_cl64(RAX); });
        push_both({IR_ROR_CL64, R12, 0, 0, 0, 0}, [](HostX64Enc& e) { e.ror_cl64(R12); });
        push_both({IR_ROL_CL32, RDX, 0, 0, 0, 0}, [](HostX64Enc& e) { e.rol_cl32(RDX); });
        push_both({IR_ROR_CL32, R11, 0, 0, 0, 0}, [](HostX64Enc& e) { e.ror_cl32(R11); });
        for (uint8_t cc = 0; cc < 16u; cc++) {
            push_both({IR_CMOVCC64, R12, R9, 0, cc, 0}, [cc](HostX64Enc& e) { e.cmovcc64(cc, R12, R9); });
            push_both({IR_CMOVCC32, R8, R15, 0, cc, 0}, [cc](HostX64Enc& e) { e.cmovcc32(cc, R8, R15); });
        }
        push_both({IR_LEA_SIB, RAX, 255u, 0, (2u << 8) | RCX, 0},
                  [](HostX64Enc& e) { e.lea_sib(RAX, 255u, RCX, 2, 0); });
        push_both({IR_LEA_SIB, R15, 255u, 0, (3u << 8) | R12, (uint64_t)(int64_t)(-16)},
                  [](HostX64Enc& e) { e.lea_sib(R15, 255u, R12, 3, -16); });
        push_both({IR_LEA_SIB, RDX, RAX, 0, (2u << 8) | RCX, 0},
                  [](HostX64Enc& e) { e.lea_sib(RDX, RAX, RCX, 2, 0); });
        push_both({IR_LEA_SIB, RAX, RBP, 0, (3u << 8) | RCX, 0},
                  [](HostX64Enc& e) { e.lea_sib(RAX, RBP, RCX, 3, 0); });
        push_both({IR_LEA_SIB, R15, R13, 0, (1u << 8) | R12, 0},
                  [](HostX64Enc& e) { e.lea_sib(R15, R13, R12, 1, 0); });
        push_both({IR_LEA_SIB, RAX, R12, 0, (0u << 8) | R8, 0},
                  [](HostX64Enc& e) { e.lea_sib(RAX, R12, R8, 0, 0); });
        push_both({IR_LEA_SIB, RDI, RSP, 0, (2u << 8) | RDX, 16},
                  [](HostX64Enc& e) { e.lea_sib(RDI, RSP, RDX, 2, 16); });
        push_both({IR_LEA_SIB, RBX, RSI, 0, (3u << 8) | RDI, 0x12345},
                  [](HostX64Enc& e) { e.lea_sib(RBX, RSI, RDI, 3, 0x12345); });
        push_both({IR_RET, 0, 0, 0, 0, 0}, [](HostX64Enc& e) { e.ret(); });

        IrFuncMeta vmeta{0, (uint32_t)ir_ops.size(), 0x1Fu, -16};
        std::string verr;
        CHECK(verify_ir_function("all_o2_ops_fn", vmeta, (uint32_t)ir_ops.size(), ir_ops.data(), verr));

        host_asm::MiniGasWavePack pack;
        const char* fn_name = "all_o2_ops_fn";
        pack.strs.assign(fn_name, fn_name + strlen(fn_name));
        pack.ops = ir_ops;
        pack.funcs.push_back({1u, 0u, (uint32_t)strlen(fn_name), 0u, 0u, 0u, (uint32_t)ir_ops.size(),
                              LINK_GLOBAL, 0u, 0u, 0u, 0});
        host_asm::MiniTuSlice sl{0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u};

        std::string gas_src = host_asm::serialize_mini_tu_to_gas(pack, sl);
        std::vector<uint8_t> gas_obj;
        CHECK(host_asm::assemble_gas_to_obj(gas_src, 9999u, gas_obj));
        CHECK(verify_elf64_obj(gas_obj.data(), gas_obj.size(), verr));

        // Extract .text section from GNU as ELF64 object and verify byte-for-byte identity!
        const auto* eh = reinterpret_cast<const elf64::Ehdr*>(gas_obj.data());
        const auto* sh = reinterpret_cast<const elf64::Shdr*>(gas_obj.data() + eh->e_shoff);
        const char* shstr = reinterpret_cast<const char*>(gas_obj.data() + sh[eh->e_shstrndx].sh_offset);
        bool found_text = false;
        for (uint16_t i = 0; i < eh->e_shnum; i++) {
            if (strcmp(shstr + sh[i].sh_name, ".text") == 0) {
                found_text = true;
                CHECK(sh[i].sh_size == enc_bytes.size());
                CHECK(memcmp(gas_obj.data() + sh[i].sh_offset, enc_bytes.data(), enc_bytes.size()) == 0);
                break;
            }
        }
        CHECK(found_text);
    }

    return 0;
}

static int test_avx2_fma3_and_jtable_encoding() {
    using namespace host_mini_asm;

    std::vector<uint8_t> enc_bytes;
    std::vector<MiniElfSec::PendingReloc> enc_rels;
    HostX64Enc enc(enc_bytes, enc_rels);
    std::vector<IrOp> ir_ops;

    auto push_both = [&](const IrOp& op, auto fn) {
        ir_ops.push_back(op);
        fn(enc);
    };

    // AVX2 loads/stores (256-bit & 128-bit, base+disp, RBP/R12/R13, SIB with/without base & high regs)
    push_both({IR_VMOVUPD_YM, 0, RDI, 0, 0u, 0}, [](HostX64Enc& e) { e.vmovupd_ym(0, RDI, 0, 0u); });
    push_both({IR_VMOVUPD_YM, 15, R12, 0, 0u, 32}, [](HostX64Enc& e) { e.vmovupd_ym(15, R12, 32, 0u); });
    push_both({IR_VMOVUPD_YM, 9, R13, 0, 0x8000u | (3u << 8) | R11, (uint64_t)(int64_t)(-8)},
              [](HostX64Enc& e) { e.vmovupd_ym(9, R13, -8, 0x8000u | (3u << 8) | R11); });
    push_both({IR_VMOVUPD_YM, 3, RSI, 0, 0x18000u | (3u << 8) | RAX, 16},
              [](HostX64Enc& e) { e.vmovupd_ym(3, RSI, 16, 0x18000u | (3u << 8) | RAX); });
    push_both({IR_VMOVUPD_MY, R14, 12, 0, 0x8000u | (3u << 8) | R9, 0},
              [](HostX64Enc& e) { e.vmovupd_my(R14, 0, 12, 0x8000u | (3u << 8) | R9); });
    push_both({IR_VMOVUPS_YM, 4, RBP, 0, 0u, (uint64_t)(int64_t)(-64)},
              [](HostX64Enc& e) { e.vmovups_ym(4, RBP, -64, 0u); });
    push_both({IR_VMOVUPS_MY, RDX, 11, 0, 0x10000u, 128},
              [](HostX64Enc& e) { e.vmovups_my(RDX, 128, 11, 0x10000u); });
    push_both({IR_VMOVDQU_YM, 8, R15, 0, 0x8000u | (2u << 8) | RCX, 0},
              [](HostX64Enc& e) { e.vmovdqu_ym(8, R15, 0, 0x8000u | (2u << 8) | RCX); });
    push_both({IR_VMOVDQU_MY, R14, 7, 0, 0x18000u | (2u << 8) | R10, (uint64_t)(int64_t)(-4)},
              [](HostX64Enc& e) { e.vmovdqu_my(R14, -4, 7, 0x18000u | (2u << 8) | R10); });
    push_both({IR_VMOVSD_XM, 14, R8, 0, 0x8000u | (3u << 8) | R11, 8},
              [](HostX64Enc& e) { e.vmovsd_xm(14, R8, 8, 0x8000u | (3u << 8) | R11); });
    push_both({IR_VMOVSD_MX, R9, 6, 0, 0x8000u | (3u << 8) | RAX, 0},
              [](HostX64Enc& e) { e.vmovsd_mx(R9, 0, 6, 0x8000u | (3u << 8) | RAX); });
    push_both({IR_VMOVAPD_RR, 13, 5, 0, 0u, 0}, [](HostX64Enc& e) { e.vmovapd_rr(13, 5, true); });
    push_both({IR_VMOVAPD_RR, 2, 10, 0, 0x100u, 0}, [](HostX64Enc& e) { e.vmovapd_rr(2, 10, false); });

    // Broadcasts (reg & mem, 256b & 128b)
    push_both({IR_VBROADCASTSD_YR, 12, 6, 0, 0u, 0}, [](HostX64Enc& e) { e.vbroadcastsd_yr(12, 6); });
    push_both({IR_VBROADCASTSD_YM, 15, RBP, 0, 0u, (uint64_t)(int64_t)(-48)},
              [](HostX64Enc& e) { e.vbroadcastsd_ym(15, RBP, -48, 0u); });
    push_both({IR_VBROADCASTSS_YR, 3, 9, 0, 0u, 0}, [](HostX64Enc& e) { e.vbroadcastss_yr(3, 9, true); });
    push_both({IR_VBROADCASTSS_YM, 10, RDI, 0, 0x10000u, 4},
              [](HostX64Enc& e) { e.vbroadcastss_ym(10, RDI, 4, 0x10000u); });
    push_both({IR_VPBROADCASTD_YR, 11, 0, 0, 0u, 0}, [](HostX64Enc& e) { e.vpbroadcastd_yr(11, 0, true); });
    push_both({IR_VPBROADCASTD_YM, 5, R12, 0, 0x10000u, 0},
              [](HostX64Enc& e) { e.vpbroadcastd_ym(5, R12, 0, 0x10000u); });
    push_both({IR_VPBROADCASTQ_YR, 14, 15, 0, 0u, 0}, [](HostX64Enc& e) { e.vpbroadcastq_yr(14, 15, true); });
    push_both({IR_VPBROADCASTQ_YM, 1, RBP, 0, 0u, (uint64_t)(int64_t)(-16)},
              [](HostX64Enc& e) { e.vpbroadcastq_ym(1, RBP, -16, 0u); });

    // Packed FP64 / FP32 ALU & Sqrt
    push_both({IR_VADDPD, 1, 2, 0, 3u, 0}, [](HostX64Enc& e) { e.vaddpd(1, 2, 3, true); });
    push_both({IR_VSUBPD, 15, 14, 0, 13u, 0}, [](HostX64Enc& e) { e.vsubpd(15, 14, 13, true); });
    push_both({IR_VMULPD, 9, 0, 0, 8u | 0x100u, 0}, [](HostX64Enc& e) { e.vmulpd(9, 0, 8, false); });
    push_both({IR_VDIVPD, 4, 11, 0, 7u, 0}, [](HostX64Enc& e) { e.vdivpd(4, 11, 7, true); });
    push_both({IR_VADDPS, 0, 12, 0, 15u, 0}, [](HostX64Enc& e) { e.vaddps(0, 12, 15, true); });
    push_both({IR_VSUBPS, 6, 5, 0, 4u | 0x100u, 0}, [](HostX64Enc& e) { e.vsubps(6, 5, 4, false); });
    push_both({IR_VMULPS, 8, 9, 0, 10u, 0}, [](HostX64Enc& e) { e.vmulps(8, 9, 10, true); });
    push_both({IR_VDIVPS, 13, 1, 0, 2u, 0}, [](HostX64Enc& e) { e.vdivps(13, 1, 2, true); });
    push_both({IR_VSQRTPD, 12, 3, 0, 0u, 0}, [](HostX64Enc& e) { e.vsqrtpd(12, 3, true); });
    push_both({IR_VSQRTPS, 7, 14, 0, 0x100u, 0}, [](HostX64Enc& e) { e.vsqrtps(7, 14, false); });

    // FMA3 (256-bit, 128-bit, scalar sd/ss)
    push_both({IR_VFMADD231PD, 1, 10, 0, 15u, 0}, [](HostX64Enc& e) { e.vfmadd231pd(1, 10, 15, true); });
    push_both({IR_VFMADD213PD, 14, 8, 0, 3u, 0}, [](HostX64Enc& e) { e.vfmadd213pd(14, 8, 3, true); });
    push_both({IR_VFMSUB231PD, 2, 12, 0, 9u | 0x100u, 0}, [](HostX64Enc& e) { e.vfmsub231pd(2, 12, 9, false); });
    push_both({IR_VFNMADD231PD, 11, 4, 0, 13u, 0}, [](HostX64Enc& e) { e.vfnmadd231pd(11, 4, 13, true); });
    push_both({IR_VFMADD231PS, 5, 6, 0, 7u, 0}, [](HostX64Enc& e) { e.vfmadd231ps(5, 6, 7, true); });
    push_both({IR_VFMADD213PS, 15, 0, 0, 14u | 0x100u, 0}, [](HostX64Enc& e) { e.vfmadd213ps(15, 0, 14, false); });
    push_both({IR_VFMADD231SD, 6, 1, 0, 12u, 0}, [](HostX64Enc& e) { e.vfmadd231sd(6, 1, 12); });
    push_both({IR_VFMADD231SS, 13, 9, 0, 2u, 0}, [](HostX64Enc& e) { e.vfmadd231ss(13, 9, 2); });

    // Packed Integer ALU & Bitwise & Immediate Shifts
    push_both({IR_VPADDD, 0, 1, 0, 2u, 0}, [](HostX64Enc& e) { e.vpaddd(0, 1, 2, true); });
    push_both({IR_VPSUBD, 12, 13, 0, 14u | 0x100u, 0}, [](HostX64Enc& e) { e.vpsubd(12, 13, 14, false); });
    push_both({IR_VPMULLD, 15, 11, 0, 9u, 0}, [](HostX64Enc& e) { e.vpmulld(15, 11, 9, true); });
    push_both({IR_VPADDQ, 3, 4, 0, 8u, 0}, [](HostX64Enc& e) { e.vpaddq(3, 4, 8, true); });
    push_both({IR_VPSUBQ, 9, 10, 0, 11u, 0}, [](HostX64Enc& e) { e.vpsubq(9, 10, 11, true); });
    push_both({IR_VPMULUDQ, 7, 15, 0, 6u, 0}, [](HostX64Enc& e) { e.vpmuludq(7, 15, 6, true); });
    push_both({IR_VPADDB, 2, 3, 0, 4u, 0}, [](HostX64Enc& e) { e.vpaddb(2, 3, 4, true); });
    push_both({IR_VPADDW, 10, 11, 0, 12u, 0}, [](HostX64Enc& e) { e.vpaddw(10, 11, 12, true); });
    push_both({IR_VPAND, 5, 6, 0, 7u, 0}, [](HostX64Enc& e) { e.vpand(5, 6, 7, true); });
    push_both({IR_VPOR, 8, 9, 0, 10u, 0}, [](HostX64Enc& e) { e.vpor(8, 9, 10, true); });
    push_both({IR_VPXOR, 14, 14, 0, 14u, 0}, [](HostX64Enc& e) { e.vpxor(14, 14, 14, true); });
    push_both({IR_VPSLLD_I, 11, 3, 0, 0u, 2}, [](HostX64Enc& e) { e.vpslld_i(11, 3, 2, true); });
    push_both({IR_VPSRLD_I, 4, 12, 0, 0x100u, 29}, [](HostX64Enc& e) { e.vpsrld_i(4, 12, 29, false); });
    push_both({IR_VPSRAD_I, 15, 14, 0, 0x100u, 31}, [](HostX64Enc& e) { e.vpsrad_i(15, 14, 31, false); });
    push_both({IR_VPSLLQ_I, 2, 9, 0, 0u, 7}, [](HostX64Enc& e) { e.vpsllq_i(2, 9, 7, true); });
    push_both({IR_VPSRLQ_I, 13, 0, 0, 0u, 32}, [](HostX64Enc& e) { e.vpsrlq_i(13, 0, 32, true); });
    push_both({IR_VPSRLDQ_I, 6, 15, 0, 0x100u, 8}, [](HostX64Enc& e) { e.vpsrldq_i(6, 15, 8, false); });

    // Extract / Horizontal / Permute / Convert / Vzeroupper
    push_both({IR_VEXTRACTF128, 3, 12, 0, 0u, 1}, [](HostX64Enc& e) { e.vextractf128(3, 12, 1); });
    push_both({IR_VEXTRACTI128, 14, 5, 0, 0u, 1}, [](HostX64Enc& e) { e.vextracti128(14, 5, 1); });
    push_both({IR_VHADDPD, 1, 2, 0, 10u, 0}, [](HostX64Enc& e) { e.vhaddpd(1, 2, 10, true); });
    push_both({IR_VPHADDD, 8, 7, 0, 6u | 0x100u, 0}, [](HostX64Enc& e) { e.vphaddd(8, 7, 6, false); });
    push_both({IR_VPERMPD_I, 15, 4, 0, 0u, 0x4E}, [](HostX64Enc& e) { e.vpermpd_i(15, 4, 0x4E); });
    push_both({IR_VPUNPCKLQDQ, 3, 11, 0, 12u, 0}, [](HostX64Enc& e) { e.vpunpcklqdq(3, 11, 12, true); });
    push_both({IR_VPUNPCKHQDQ, 13, 0, 0, 15u, 0}, [](HostX64Enc& e) { e.vpunpckhqdq(13, 0, 15, true); });
    push_both({IR_VCVTDQ2PD, 10, 5, 0, 0u, 0}, [](HostX64Enc& e) { e.vcvtdq2pd(10, 5, true); });
    push_both({IR_VCVTTPD2DQ, 6, 14, 0, 0u, 0}, [](HostX64Enc& e) { e.vcvttpd2dq(6, 14, true); });
    push_both({IR_VZEROUPPER, 0, 0, 0, 0u, 0}, [](HostX64Enc& e) { e.vzeroupper(); });

    // In-.text PIC-safe Jump-Table (IR_JTABLE_JMP + 2 IR_JTABLE_TARGET entries + 2 target blocks!)
    uint32_t jtbl_jmp_idx = (uint32_t)ir_ops.size();
    uint32_t jtbl_tbl_idx = jtbl_jmp_idx + 1u;
    uint32_t tgt0_idx     = jtbl_tbl_idx + 2u;
    uint32_t tgt1_idx     = tgt0_idx + 2u;
    uint32_t jmp_byte_pos = (uint32_t)enc_bytes.size();
    push_both({IR_JTABLE_JMP, R10, RAX, 0, 2u, jtbl_tbl_idx}, [](HostX64Enc& e) { e.jtable_jmp(R10, RAX); });
    uint32_t tbl_byte_pos = (uint32_t)enc_bytes.size();
    enc.patch_branch(jmp_byte_pos + 3u, tbl_byte_pos);
    uint32_t t0_slot = (uint32_t)enc_bytes.size();
    push_both({IR_JTABLE_TARGET, 0, 0, 1u, jtbl_tbl_idx, tgt0_idx}, [](HostX64Enc& e) { e.emit32(0u); });
    uint32_t t1_slot = (uint32_t)enc_bytes.size();
    push_both({IR_JTABLE_TARGET, 0, 0, 0u, jtbl_tbl_idx, tgt1_idx}, [](HostX64Enc& e) { e.emit32(0u); });
    uint32_t tgt0_byte_pos = (uint32_t)enc_bytes.size();
    push_both({IR_MOV_RI32, RAX, 0, 1u, 0u, 11}, [](HostX64Enc& e) { e.mov_ri32(RAX, 11); });
    push_both({IR_RET, 0, 0, 0u, 0u, 0}, [](HostX64Enc& e) { e.ret(); });
    uint32_t tgt1_byte_pos = (uint32_t)enc_bytes.size();
    push_both({IR_MOV_RI32, RAX, 0, 1u, 0u, 22}, [](HostX64Enc& e) { e.mov_ri32(RAX, 22); });
    push_both({IR_RET, 0, 0, 0u, 0u, 0}, [](HostX64Enc& e) { e.ret(); });
    enc.patch32(t0_slot, (uint32_t)((int32_t)tgt0_byte_pos - (int32_t)tbl_byte_pos));
    enc.patch32(t1_slot, (uint32_t)((int32_t)tgt1_byte_pos - (int32_t)tbl_byte_pos));

    IrFuncMeta vmeta{0, (uint32_t)ir_ops.size(), 0x1Fu, -16};
    std::string verr;
    if (!verify_ir_function("all_avx2_jtable_fn", vmeta, (uint32_t)ir_ops.size(), ir_ops.data(), verr)) {
        fprintf(stderr, "verify_ir_function failed: %s\n", verr.c_str());
        return 1;
    }

    host_asm::MiniGasWavePack pack;
    const char* fn_name = "all_avx2_jtable_fn";
    pack.strs.assign(fn_name, fn_name + strlen(fn_name));
    pack.ops = ir_ops;
    pack.funcs.push_back({1u, 0u, (uint32_t)strlen(fn_name), 0u, 0u, 0u, (uint32_t)ir_ops.size(),
                          LINK_GLOBAL, 0u, 0u, 0u, 0});
    host_asm::MiniTuSlice sl{0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u};

    std::string gas_src = host_asm::serialize_mini_tu_to_gas(pack, sl);
    std::vector<uint8_t> gas_obj;
    if (!host_asm::assemble_gas_to_obj(gas_src, 9998u, gas_obj)) {
        fprintf(stderr, "GNU as failed on AVX2/JTABLE gas:\n%s\n", gas_src.c_str());
        return 1;
    }
    CHECK(verify_elf64_obj(gas_obj.data(), gas_obj.size(), verr));

    const auto* eh = reinterpret_cast<const elf64::Ehdr*>(gas_obj.data());
    const auto* sh = reinterpret_cast<const elf64::Shdr*>(gas_obj.data() + eh->e_shoff);
    const char* shstr = reinterpret_cast<const char*>(gas_obj.data() + sh[eh->e_shstrndx].sh_offset);
    bool found_text = false;
    for (uint16_t i = 0; i < eh->e_shnum; i++) {
        if (strcmp(shstr + sh[i].sh_name, ".text") == 0) {
            found_text = true;
            if (sh[i].sh_size != enc_bytes.size() ||
                memcmp(gas_obj.data() + sh[i].sh_offset, enc_bytes.data(), enc_bytes.size()) != 0) {
                fprintf(stderr, "AVX2/JTABLE byte mismatch! enc=%zu gas=%llu\n",
                        enc_bytes.size(), (unsigned long long)sh[i].sh_size);
                const uint8_t* gb = gas_obj.data() + sh[i].sh_offset;
                size_t mn = std::min(enc_bytes.size(), (size_t)sh[i].sh_size);
                for (size_t k = 0; k < mn; k++) {
                    if (gb[k] != enc_bytes[k]) {
                        fprintf(stderr, "First diff at byte %zu: enc=0x%02x gas=0x%02x\n", k, enc_bytes[k], gb[k]);
                        break;
                    }
                }
                return 1;
            }
            break;
        }
    }
    CHECK(found_text);
    return 0;
}

static int test_experiments_registry() {
    using namespace gpucc::experiments;
    ExperimentConfig cfg;
    std::string err;

    // Empty / unset / whitespace
    CHECK(parse_experiments(nullptr, cfg, err));
    CHECK(cfg.empty() && !cfg.explicit_none);
    CHECK(cfg.to_canonical_string() == "none");
    CHECK(cfg.to_json_array() == "[]");

    CHECK(parse_experiments("", cfg, err));
    CHECK(cfg.empty() && !cfg.explicit_none);
    CHECK(parse_experiments("   ", cfg, err));
    CHECK(cfg.empty() && !cfg.explicit_none);

    // Sole "none"
    CHECK(parse_experiments("none", cfg, err));
    CHECK(cfg.empty() && cfg.explicit_none);
    CHECK(cfg.to_canonical_string() == "none");

    // Reject "none" combined with other tokens
    CHECK(!parse_experiments("none,parse", cfg, err));
    CHECK(!err.empty());
    CHECK(!parse_experiments("parse,none", cfg, err));
    CHECK(!parse_experiments("none,none", cfg, err));

    // Reject unknown tokens & empty segments
    CHECK(!parse_experiments("unknown_flag", cfg, err));
    CHECK(err.find("unknown_flag") != std::string::npos);
    CHECK(!parse_experiments("parse,,decl", cfg, err));
    CHECK(!parse_experiments(",parse", cfg, err));
    CHECK(!parse_experiments("parse,", cfg, err));

    // Dependency validation: replay and patch require manifest
    CHECK(!parse_experiments("replay", cfg, err));
    CHECK(err.find("manifest") != std::string::npos);
    CHECK(!parse_experiments("patch", cfg, err));
    CHECK(err.find("manifest") != std::string::npos);
    CHECK(parse_experiments("manifest,replay", cfg, err));
    CHECK(cfg.has(Experiment::Manifest) && cfg.has(Experiment::Replay));
    CHECK(cfg.to_canonical_string() == "manifest,replay");
    CHECK(cfg.to_json_array() == "[\"manifest\",\"replay\"]");

    // Canonical ordering & all 12 tokens
    CHECK(parse_experiments("startup,pipeline,writev,views,headers,bfs,decl,inline,parse,patch,replay,manifest", cfg, err));
    CHECK(cfg.to_canonical_string() ==
          "manifest,replay,patch,parse,inline,decl,bfs,headers,views,writev,pipeline,startup");

    // Standalone tokens without dependencies
    for (const char* tok : {"manifest", "parse", "inline", "decl", "bfs", "headers", "views", "writev", "pipeline", "startup"}) {
        CHECK(parse_experiments(tok, cfg, err));
        CHECK(cfg.to_canonical_string() == tok);
    }

    // ActiveExperimentsGuard RAII scope
    {
        CHECK(parse_experiments("parse,decl", cfg, err));
        ActiveExperimentsGuard g(cfg);
        CHECK(is_enabled(Experiment::Parse));
        CHECK(is_enabled(Experiment::Decl));
        CHECK(!is_enabled(Experiment::Manifest));
    }

    // Boolean env normalization
    CHECK(!parse_bool_env_value(nullptr));
    CHECK(!parse_bool_env_value(""));
    CHECK(!parse_bool_env_value("0"));
    CHECK(!parse_bool_env_value("false"));
    CHECK(!parse_bool_env_value("FALSE"));
    CHECK(!parse_bool_env_value("off"));
    CHECK(!parse_bool_env_value("no"));
    CHECK(parse_bool_env_value("1"));
    CHECK(parse_bool_env_value("true"));
    CHECK(parse_bool_env_value("yes"));
    CHECK(is_known_bool_env_key("GPUCC_NO_TU_CACHE"));
    CHECK(is_known_bool_env_key("GPUCC_NO_LEAN"));
    CHECK(is_known_bool_env_key("GPUCC_NO_GPU_BZIMAGE"));
    CHECK(!is_known_bool_env_key("GPUCC_EXPERIMENTS"));
    CHECK(!is_known_bool_env_key("GPUCC_CACHE_DIR"));
    return 0;
}

static int test_experiments_parser() {
    using gpucc::klink::gpucc_experiment_enabled;
    const char* prev = std::getenv("GPUCC_EXPERIMENTS");
    std::string saved = prev ? prev : "";
    bool had_prev = (prev != nullptr);
    auto restore = [&]() {
        if (had_prev) setenv("GPUCC_EXPERIMENTS", saved.c_str(), 1);
        else unsetenv("GPUCC_EXPERIMENTS");
    };

    unsetenv("GPUCC_EXPERIMENTS");
    CHECK(!gpucc_experiment_enabled("writev"));

    setenv("GPUCC_EXPERIMENTS", "", 1);
    CHECK(!gpucc_experiment_enabled("writev"));

    setenv("GPUCC_EXPERIMENTS", "none", 1);
    CHECK(!gpucc_experiment_enabled("writev"));

    setenv("GPUCC_EXPERIMENTS", "writev", 1);
    CHECK(gpucc_experiment_enabled("writev"));
    CHECK(!gpucc_experiment_enabled("parse"));

    setenv("GPUCC_EXPERIMENTS", "parse, writev , decl", 1);
    CHECK(gpucc_experiment_enabled("writev"));
    CHECK(gpucc_experiment_enabled("parse"));
    CHECK(gpucc_experiment_enabled("decl"));
    CHECK(!gpucc_experiment_enabled("writev2"));

    setenv("GPUCC_EXPERIMENTS", "writev,none", 1);
    CHECK(!gpucc_experiment_enabled("writev"));

    setenv("GPUCC_EXPERIMENTS", "none,writev", 1);
    CHECK(!gpucc_experiment_enabled("writev"));

    setenv("GPUCC_EXPERIMENTS", "writev2,mywritev", 1);
    CHECK(!gpucc_experiment_enabled("writev"));

    restore();
    return 0;
}

static std::vector<uint8_t> make_stored_deflate_body(const std::vector<uint8_t>& payload) {
    static constexpr size_t kBlockMax = 65535u;
    size_t n = payload.size();
    size_t num_blocks = (n == 0) ? 1u : ((n - 1u) / kBlockMax + 1u);
    std::vector<uint8_t> body;
    body.reserve(n + num_blocks * 5u);
    for (size_t b = 0; b < num_blocks; ++b) {
        size_t off = b * kBlockMax;
        size_t blen = (n > off) ? std::min(kBlockMax, n - off) : 0u;
        uint8_t hdr0 = (b + 1u == num_blocks) ? 0x01u : 0x00u;
        uint16_t len16 = static_cast<uint16_t>(blen);
        uint16_t nlen16 = static_cast<uint16_t>(~len16);
        body.push_back(hdr0);
        body.push_back(static_cast<uint8_t>(len16 & 0xFFu));
        body.push_back(static_cast<uint8_t>((len16 >> 8) & 0xFFu));
        body.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
        body.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xFFu));
        if (blen > 0) {
            body.insert(body.end(), payload.begin() + off, payload.begin() + off + blen);
        }
    }
    return body;
}

static int test_stored_deflate_iovecs_and_writev() {
    using namespace gpucc::klink;

    std::string tmp_dir = "/tmp/gpucc_test_writev_" + std::to_string(::getpid());
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    struct Cleanup {
        std::string dir;
        ~Cleanup() { std::filesystem::remove_all(dir); }
    } cleanup{tmp_dir};

    // 1. Boundary payload sizes: 0, 1, 65534, 65535, 65536, 131070, 131071
    const size_t sizes[] = {0, 1, 65534, 65535, 65536, 131070, 131071};
    for (size_t sz : sizes) {
        std::vector<uint8_t> payload(sz);
        for (size_t i = 0; i < sz; ++i) payload[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        std::vector<uint8_t> body = make_stored_deflate_body(payload);

        std::vector<struct iovec> iovs;
        std::string err;
        CHECK(build_stored_deflate_iovecs(body.data(), body.size(), sz, iovs, err, true));

        // Write via writev_file_all with small forced iov_limit=2 (tests batching on multi-block payloads!)
        std::string out_path = tmp_dir + "/full_" + std::to_string(sz) + ".bin";
        CHECK(gpucc::writev_file_all(out_path, iovs.data(), iovs.size(), 0755, err, 2));

        std::ifstream ifs(out_path, std::ios::binary);
        std::vector<uint8_t> got((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        CHECK(got == payload);

        // Verify unaligned 4-chunk splits (including mid-header and mid-payload boundaries!)
        size_t splits[5] = {0, 0, 0, 0, body.size()};
        if (body.size() >= 8) {
            splits[1] = 3; // mid 5-byte header of block 0!
            splits[2] = 7;
            splits[3] = std::max<size_t>(splits[2], (body.size() > 65542u) ? 65542u : (body.size() * 3u / 4u));
        } else {
            for (int c = 1; c < 4; ++c) splits[c] = (body.size() * static_cast<size_t>(c)) / 4u;
        }

        std::string chunk_path = tmp_dir + "/chunk_" + std::to_string(sz) + ".bin";
        int fd = ::open(chunk_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        CHECK(fd >= 0);
        size_t tot_chunk_bytes = 0;
        for (int c = 0; c < 4; ++c) {
            std::vector<struct iovec> ciovs;
            size_t cbytes = 0;
            CHECK(build_stored_deflate_chunk_iovecs(
                body.data(), body.size(), sz, splits[c], splits[c + 1], ciovs, cbytes, err, true));
            if (!ciovs.empty()) {
                CHECK(gpucc::writev_all_fd(fd, ciovs.data(), ciovs.size(), err, 2));
            }
            tot_chunk_bytes += cbytes;
        }
        CHECK(::close(fd) == 0);
        CHECK(tot_chunk_bytes == sz);

        std::ifstream cifs(chunk_path, std::ios::binary);
        std::vector<uint8_t> cgot((std::istreambuf_iterator<char>(cifs)), std::istreambuf_iterator<char>());
        CHECK(cgot == payload);
    }

    // 2. > IOV_MAX blocks test: 1,030 full blocks + 123 tail bytes = 1,031 stored blocks (> SC_IOV_MAX = 1024!)
    {
        const size_t big_sz = 1030u * 65535u + 123u;
        std::vector<uint8_t> big_payload(big_sz);
        for (size_t i = 0; i < big_sz; ++i) big_payload[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
        std::vector<uint8_t> big_body = make_stored_deflate_body(big_payload);

        std::vector<struct iovec> big_iovs;
        std::string err;
        CHECK(build_stored_deflate_iovecs(big_body.data(), big_body.size(), big_sz, big_iovs, err, true));
        CHECK(big_iovs.size() == 1031u);

        // Write to /dev/shm temp file (fast & plenty of space) using real system SC_IOV_MAX batching!
        std::string big_out = "/dev/shm/gpucc_test_writev_big_" + std::to_string(::getpid()) + ".bin";
        CHECK(gpucc::writev_file_all(big_out, big_iovs.data(), big_iovs.size(), 0755, err));
        struct stat st{};
        CHECK(::stat(big_out.c_str(), &st) == 0);
        CHECK(static_cast<size_t>(st.st_size) == big_sz);
        // Spot check start, mid-boundary around block 1024, and end
        int rfd = ::open(big_out.c_str(), O_RDONLY);
        CHECK(rfd >= 0);
        std::vector<uint8_t> check_buf(4096);
        size_t check_offs[] = {0, 1023u * 65535u, 1024u * 65535u - 100u, big_sz - 4096u};
        for (size_t off : check_offs) {
            CHECK(::pread(rfd, check_buf.data(), check_buf.size(), static_cast<off_t>(off)) == (ssize_t)check_buf.size());
            CHECK(std::memcmp(check_buf.data(), big_payload.data() + off, check_buf.size()) == 0);
        }
        ::close(rfd);
        ::unlink(big_out.c_str());
    }

    // 3. Simulated short/partial writes mid-iovec, EINTR, iov_limit=4, max_bytes_per_call=19, zero-progress, ENOSPC
    {
        std::vector<uint8_t> src(500);
        for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i * 53u + 3u) & 0xFFu);
        std::vector<struct iovec> iovs;
        size_t pos = 0;
        for (int k = 0; k < 20; ++k) {
            size_t len = (k == 19) ? (src.size() - pos) : (10u + (k % 5) * 7u);
            if (k == 5) {
                // Inject an empty iovec to confirm it is skipped safely
                iovs.push_back(iovec{src.data() + pos, 0});
            }
            iovs.push_back(iovec{src.data() + pos, len});
            pos += len;
        }
        CHECK(pos == src.size());

        std::vector<uint8_t> captured;
        int call_num = 0;
        const size_t step_pattern[] = {1, 3, 7, 13, 2, 11};
        std::string err;
        bool ok = gpucc::writev_all_with_fn(
            iovs.data(), iovs.size(),
            [&](const struct iovec* v, int n) -> ssize_t {
                if (n <= 0 || n > 4) { errno = EINVAL; return -1; }
                size_t total_sub = 0;
                for (int i = 0; i < n; ++i) total_sub += v[i].iov_len;
                if (total_sub > 19u) { errno = EINVAL; return -1; }
                ++call_num;
                if (call_num % 3 == 0) {
                    errno = EINTR;
                    return -1;
                }
                size_t want = std::min(total_sub, step_pattern[call_num % 6]);
                size_t left = want;
                for (int i = 0; i < n && left > 0; ++i) {
                    size_t take = std::min(left, v[i].iov_len);
                    const uint8_t* p = static_cast<const uint8_t*>(v[i].iov_base);
                    captured.insert(captured.end(), p, p + take);
                    left -= take;
                }
                return static_cast<ssize_t>(want);
            },
            err, /*iov_limit=*/4, /*max_bytes_per_call=*/19);
        CHECK(ok);
        CHECK(captured == src);

        // Zero-progress rejection
        err.clear();
        ok = gpucc::writev_all_with_fn(
            iovs.data(), iovs.size(),
            [](const struct iovec*, int) -> ssize_t { return 0; },
            err, 4);
        CHECK(!ok);
        CHECK(err.find("zero") != std::string::npos);

        // Hard error propagation (ENOSPC)
        err.clear();
        ok = gpucc::writev_all_with_fn(
            iovs.data(), iovs.size(),
            [](const struct iovec*, int) -> ssize_t { errno = ENOSPC; return -1; },
            err, 4);
        CHECK(!ok);
        CHECK(!err.empty());

        // Invalid target path (missing parent dir -> ENOENT) & directory path (EISDIR)
        err.clear();
        CHECK(!gpucc::writev_file_all(tmp_dir + "/no_such_dir/out.bin", iovs.data(), iovs.size(), 0755, err));
        CHECK(!err.empty());
        err.clear();
        CHECK(!gpucc::writev_file_all(tmp_dir, iovs.data(), iovs.size(), 0755, err));
        CHECK(!err.empty());
    }

    // 4. Corrupt stored-DEFLATE framing & bounds rejection
    {
        std::vector<uint8_t> payload(70000, 0x5Au);
        std::vector<uint8_t> good_body = make_stored_deflate_body(payload);
        std::vector<struct iovec> iovs;
        std::string err;

        // Truncated body_len
        CHECK(!build_stored_deflate_iovecs(good_body.data(), good_body.size() - 1u, payload.size(), iovs, err, true));
        // Overlong body_len
        CHECK(!build_stored_deflate_iovecs(good_body.data(), good_body.size() + 1u, payload.size(), iovs, err, true));
        // Out-of-bounds chunk range
        size_t cb = 0;
        CHECK(!build_stored_deflate_chunk_iovecs(good_body.data(), good_body.size(), payload.size(),
                                                 10, good_body.size() + 1u, iovs, cb, err, true));
        CHECK(!build_stored_deflate_chunk_iovecs(good_body.data(), good_body.size(), payload.size(),
                                                 50, 40, iovs, cb, err, true));

        // Corrupt BFINAL on block 0 (should be 0x00 since there are 2 blocks)
        {
            auto bad = good_body;
            bad[0] = 0x01u;
            CHECK(!build_stored_deflate_iovecs(bad.data(), bad.size(), payload.size(), iovs, err, true));
        }
        // Corrupt BFINAL on last block (block 1 should be 0x01)
        {
            auto bad = good_body;
            bad[65540u] = 0x00u;
            CHECK(!build_stored_deflate_iovecs(bad.data(), bad.size(), payload.size(), iovs, err, true));
        }
        // Corrupt LEN in block 0
        {
            auto bad = good_body;
            bad[1] ^= 0x01u;
            CHECK(!build_stored_deflate_iovecs(bad.data(), bad.size(), payload.size(), iovs, err, true));
        }
        // Corrupt NLEN in block 1
        {
            auto bad = good_body;
            bad[65540u + 4u] ^= 0x80u;
            CHECK(!build_stored_deflate_iovecs(bad.data(), bad.size(), payload.size(), iovs, err, true));
        }
    }

    return 0;
}

int main() {
    if (test_mini_elf_and_att_encoder() != 0) return 1;
    if (test_elf_merge() != 0) return 1;
    if (test_ar_writer() != 0) return 1;
    if (test_cli_parser() != 0) return 1;
    if (test_linker_cli_parser() != 0) return 1;
    if (test_ar_reader_normal_and_thin() != 0) return 1;
    if (test_ir_verifier() != 0) return 1;
    if (test_elf_verifier() != 0) return 1;
    if (test_o2_x64_encoding_and_gas_serialize() != 0) return 1;
    if (test_avx2_fma3_and_jtable_encoding() != 0) return 1;
    if (test_experiments_registry() != 0) return 1;
    if (test_experiments_parser() != 0) return 1;
    if (test_stored_deflate_iovecs_and_writev() != 0) return 1;
    printf("ALL HOST MODULE UNIT TESTS PASSED!\n");
    return 0;
}
