// Build (from this directory), MinGW:
//   g++ -std=c++20 -pthread -O2 MiniNettyDemo.cpp -o MiniNettyDemo -lws2_32
// MSVC:
//   cl /std:c++20 /EHsc /O2 MiniNettyDemo.cpp ws2_32.lib

#include "MiniNetty.hpp"


#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct Socket {
    SOCKET fd = INVALID_SOCKET;

    explicit Socket(SOCKET fd) : fd(fd) {}
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    ~Socket() {
        if (fd != INVALID_SOCKET) {
            ::closesocket(fd);
        }
    }
};

std::string exchange(int port, const std::string& message) {
    Socket socket{::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)};
    if (socket.fd == INVALID_SOCKET) {
        reactor::throw_winsock("client socket");
    }
    const DWORD timeout_ms = 2000;
    ::setsockopt(socket.fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout_ms),
                 sizeof timeout_ms);
    ::setsockopt(socket.fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout_ms),
                 sizeof timeout_ms);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<u_short>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(socket.fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
        reactor::throw_winsock("connect");
    }

    std::size_t sent = 0;
    while (sent < message.size()) {
        const int n = ::send(socket.fd, message.data() + sent,
                              static_cast<int>(message.size() - sent), 0);
        if (n <= 0) {
            reactor::throw_winsock("send");
        }
        sent += static_cast<std::size_t>(n);
    }

    std::string got(message.size(), '\0');
    std::size_t off = 0;
    while (off < got.size()) {
        const int n = ::recv(socket.fd, got.data() + off, static_cast<int>(got.size() - off), 0);
        if (n <= 0) {
            throw std::runtime_error("short reply: " + std::to_string(off));
        }
        off += static_cast<std::size_t>(n);
    }
    return got;
}

}  // namespace

int main() {
    try {
        reactor::MiniNetty netty(2, 2);
        netty.start();
        const int port = netty.bind();

        const std::string hello = exchange(port, "hello");
        check(hello == "HELLO", "expected HELLO");
        std::cout << "echo ok: " << hello << '\n';

        const std::string netty_reply = exchange(port, "netty");
        check(netty_reply == "NETTY", "expected NETTY");
        std::cout << "echo ok: " << netty_reply << '\n';

        netty.close();
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
