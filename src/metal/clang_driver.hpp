#pragma once
#include "compiler.hpp"
#include <filesystem>

namespace gpucc {

std::string clang_input(const std::string& name, const std::vector<std::string>& cpp,
                        std::string& diagnostics, bool arm64, bool assembly = false, bool arm_linux = false);
void write_object(const std::filesystem::path& path, const Bytes& obj, bool exclusive);

struct DarwinLink {
    // An empty entry denotes the next generated object. Preserve the
    // relative order of user-supplied files and generated objects.
    std::vector<std::string> inputs, options;
    std::filesystem::path output;
    double elapsed = 0;
    void prepare(std::vector<std::string>& files, const std::string& name);
    void publish(const std::vector<Bytes>& objects, std::string& diagnostics);
};

} // namespace gpucc
