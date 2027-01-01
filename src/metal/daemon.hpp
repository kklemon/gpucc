#pragma once

#include <functional>
#include <string>
#include <vector>

namespace gpucc {
using Request = std::vector<std::string>;
using Driver = std::function<void(const Request&, std::string&, std::string&)>;

// The existing gpucc-client wire format. Requests are serialized because
// relative input and output names are resolved in the caller's directory.
void serve(const std::string& path, const Driver& compile);
} // namespace gpucc
