#include "arm64_macho.hpp"
#include <cerrno>
#include <cstdio>
#include <unistd.h>

namespace gpucc {
// Darwin archives use BSD extended names and a little-endian ranlib
// index. Read final Mach-O symbols so aliases and file-scope assembly
// are indexed too. Neither imports nor private definitions belong here.
static std::vector<std::string_view> definitions(const Bytes& member) {
    MachReader obj{member};
    std::vector<std::string_view> names;
    if (obj.word(0) != 0xfeedfacf || obj.word(4) != 0x0100000c || obj.word(12) != 1)
        throw std::runtime_error("expected an ARM64 archive member");
    uint64_t cmd = 32, end = cmd+obj.word(20);
    obj.slice(cmd,end-cmd);
    for (uint32_t n = 0; n < obj.word(16); ++n) {
        uint32_t kind = obj.word(cmd), length = obj.word(cmd+4);
        if (length < 8 || cmd+length > end) throw std::runtime_error("invalid Mach-O command");
        if (kind == 2 && length == 24) {
            uint32_t sym = obj.word(cmd+8), count = obj.word(cmd+12);
            uint32_t str = obj.word(cmd+16), bytes = obj.word(cmd+20);
            obj.slice(sym,16ull*count);
            obj.slice(str,bytes);
            for (uint32_t i = 0; i < count; ++i) {
                uint64_t at = sym+16ull*i;
                // Private extern definitions remain resolvable at static link time.
                if ((obj.word(at+4) & 0xef) != 0x0f) continue; // N_SECT | N_EXT, ignoring N_PEXT
                uint32_t off = obj.word(at);
                if (off >= bytes) throw std::runtime_error("invalid Mach-O symbol offset");
                names.push_back(obj.name(uint64_t(str)+off,bytes-off));
            }
            return names;
        }
        cmd += length;
    }
    throw std::runtime_error("missing Mach-O symbol table");
}

bool write_darwin_archive(int fd, const std::vector<std::string>& names, const std::vector<Bytes>& objects) {
    if (names.size() != objects.size()) return false;
    auto align8 = [](uint64_t n) { return (n+7) & ~uint64_t(7); };
    auto header_size = [&](std::string_view name) { return align8(60+name.size()); };
    std::vector<std::vector<std::string_view>> symbols;
    uint64_t count = 0, strings = 0;
    for (const auto& member : objects) {
        auto defs = definitions(member);
        count += defs.size();
        for (auto name : defs) strings += name.size()+1;
        symbols.push_back(std::move(defs));
    }
    // The 32-bit index contains a byte count, (string offset, member
    // header offset) pairs, a string byte count and NUL-terminated names.
    constexpr std::string_view table = "__.SYMDEF";
    uint64_t bytes = align8(8+8*count+strings);
    uint64_t offset = 8+header_size(table)+bytes;
    if (offset > UINT32_MAX) return false;
    Bytes index(bytes);
    size_t pos = 0, start = 8+8*count, cursor = start;
    auto word = [&](uint32_t value) { memcpy(index.data()+pos,&value,4); pos += 4; };
    word(8*count);
    for (size_t i = 0; i < objects.size(); ++i) {
        if (offset > UINT32_MAX) return false;
        for (auto symbol : symbols[i]) {
            word(cursor-start);
            word(offset);
            memcpy(index.data()+cursor,symbol.data(),symbol.size());
            cursor += symbol.size()+1;
        }
        offset += header_size(names[i])+align8(objects[i].size());
    }
    word(strings);
    auto write_bytes = [&](const void* source, size_t left) {
        auto ptr = static_cast<const char*>(source);
        while (left) {
            ssize_t n = write(fd,ptr,std::min<size_t>(left,1u<<30));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            ptr += n;
            left -= n;
        }
        return true;
    };
    auto emit = [&](std::string_view name, const Bytes& data, unsigned mode) {
        if (name.empty() || name.find_first_of("\r\n") != std::string_view::npos) return false;
        auto length = header_size(name)-60, padded = align8(data.size());
        auto tag = "#1/"+std::to_string(length);
        char header[96];
        if (snprintf(header,sizeof(header),"%-16s%-12d%-6d%-6d%-8o%-10llu`\n",
                     tag.c_str(),0,0,0,mode,(unsigned long long)(length+padded)) != 60) return false;
        return write_bytes(header,60) && write_bytes(name.data(),name.size()) &&
               write_bytes("\0\0\0\0\0\0\0",length-name.size()) &&
               write_bytes(data.data(),data.size()) && write_bytes("\n\n\n\n\n\n\n",padded-data.size());
    };
    if (!write_bytes("!<arch>\n",8) || !emit(table,index,0)) return false;
    for (size_t i = 0; i < objects.size(); ++i)
        if (!emit(names[i],objects[i],0644)) return false;
    return true;
}
} // namespace gpucc
