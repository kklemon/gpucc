#include "daemon.hpp"

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace gpucc {
namespace {
using std::runtime_error;
using std::string;

volatile sig_atomic_t stopping = 0;
void request_stop(int) { stopping = 1; }

struct Fd {
    int fd;
    explicit Fd(int f) : fd(f) {
        if (fd < 0) throw runtime_error(strerror(errno));
        fcntl(fd, F_SETFD, FD_CLOEXEC);
    }
    Fd(const Fd&) = delete;
    ~Fd() { close(fd); }
};

bool same_user(int fd) {
#ifdef __APPLE__
    uid_t uid;
    gid_t gid;
    return getpeereid(fd, &uid, &gid) == 0 && uid == geteuid();
#else
    ucred cred{};
    socklen_t n = sizeof(cred);
    return getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &n) == 0 && cred.uid == geteuid();
#endif
}

struct Reader {
    int fd;
    size_t remaining = 4 << 20;

    void bytes(void* dst, size_t n) {
        if (n > remaining) throw runtime_error("oversized daemon request");
        remaining -= n;
        auto* p = static_cast<char*>(dst);
        while (n) {
            ssize_t k = read(fd, p, n);
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) throw runtime_error("incomplete daemon request");
            p += k;
            n -= k;
        }
    }
    // Both supported targets are little-endian.
    uint32_t word() {
        uint32_t v;
        bytes(&v, sizeof(v));
        return v;
    }
    string str() {
        auto n = word();
        if (n > remaining) throw runtime_error("oversized daemon string");
        string s(n, 0);
        bytes(s.data(), n);
        if (s.find('\0') != string::npos) throw runtime_error("NUL in daemon argument");
        return s;
    }
};

void reply(int fd, uint32_t status, const string& out, const string& err) {
    string response;
    auto word = [&](uint32_t v){ response.append(reinterpret_cast<const char*>(&v), sizeof(v)); };
    word(status);
    word(out.size());
    response += out;
    word(err.size());
    response += err;
    for (size_t sent = 0; sent < response.size();) {
        ssize_t n = write(fd, response.data()+sent, response.size()-sent);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return;
        sent += n;
    }
}
} // namespace

void serve(const string& path, const Driver& compile) {
    sockaddr_un addr{};
    if (path.empty() || path.size() >= sizeof(addr.sun_path)) throw runtime_error("invalid socket path");
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, path.c_str(), path.size()+1);
    Fd cwd(open(".", O_RDONLY | O_DIRECTORY));
    Fd server(socket(AF_UNIX, SOCK_STREAM, 0));
    auto mask = umask(0077);
    int rc = bind(server.fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    int error = errno;
    umask(mask);
    if (rc) throw runtime_error(path + ": " + strerror(error));
    // Never unlink a pre-existing file or another running daemon's socket.
    struct Cleanup {
        const string& path;
        struct stat bound{};
        bool active = true;
        void remove() {
            if (!active) return;
            active = false;
            struct stat now{};
            if (!lstat(path.c_str(), &now) && now.st_dev == bound.st_dev && now.st_ino == bound.st_ino)
                unlink(path.c_str());
        }
        ~Cleanup() { remove(); }
    } cleanup{path};
    if (lstat(path.c_str(), &cleanup.bound) || listen(server.fd, 64))
        throw runtime_error(strerror(errno));
    signal(SIGPIPE, SIG_IGN);
    struct sigaction action{};
    action.sa_handler = request_stop;
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, nullptr);
    sigaction(SIGTERM, &action, nullptr);

    while (!stopping) {
        pollfd wait{server.fd, POLLIN, 0};
        int ready = poll(&wait, 1, 250);
        if (ready == 0 || (ready < 0 && errno == EINTR)) continue;
        if (ready < 0) throw runtime_error(strerror(errno));
        int client = accept(server.fd, nullptr, nullptr);
        if (client < 0 && errno == EINTR) continue;
        Fd conn(client);
        if (!same_user(client)) continue;
        timeval timeout{15, 0};
        setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
        string out, err;
        uint32_t status = 0;
        try {
            Reader in{client};
            if (in.word() != 0x47505543u) continue;
            uint32_t cmd = in.word();
            if (cmd == 2) {
                cleanup.remove();
                reply(client, 0, "", "");
                return;
            }
            if (cmd != 1) continue;
            auto directory = in.str();
            auto env = in.word();
            if (env > 32) throw runtime_error("invalid environment count");
            // CUDA-specific client settings do not change the server environment.
            while (env--) { in.str(); in.str(); }
            uint32_t argc = in.word();
            if (!argc || argc > 65536) throw runtime_error("invalid argument count");
            Request args;
            while (argc--) args.push_back(in.str());
            if (directory.empty() || directory[0] != '/' || chdir(directory.c_str()))
                throw runtime_error("cannot enter client working directory");
            compile(args, out, err);
        } catch (const std::exception& e) {
            err += string("gpucc: ") + e.what() + "\n";
            status = 1;
        }
        if (fchdir(cwd.fd)) throw runtime_error("cannot restore server working directory");
        reply(client, status, out, err);
    }
}
} // namespace gpucc
