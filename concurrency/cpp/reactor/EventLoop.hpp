#pragma once

// One thread blocked in Winsock select(). C++20 has threads and std::latch, but no
// Selector, so a loopback TCP pair stands in for Java's Selector.wakeup(): another
// thread writes one byte, select returns, and this thread drains the task queue.
//
// Channels are touched only on this thread. Other threads call submit().

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <winsock2.h>
#include <ws2tcpip.h>

#include <atomic>
#include <deque>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _MSC_VER
#pragma comment(lib, "ws2_32.lib")
#endif

namespace reactor {

inline void ensure_winsock() {
    static const int started = [] {
        WSADATA data{};
        if (::WSAStartup(MAKEWORD(2, 2), &data) != 0) {
            throw std::runtime_error("WSAStartup failed");
        }
        return 1;
    }();
    (void)started;
}

inline void throw_winsock(const char* what) {
    throw std::runtime_error(std::string(what) + " (" + std::to_string(::WSAGetLastError()) + ")");
}

inline void set_nonblocking(SOCKET fd) {
    u_long enabled = 1;
    if (::ioctlsocket(fd, FIONBIO, &enabled) != 0) {
        throw_winsock("ioctlsocket");
    }
}

enum class Interest { none, accept, read, write };

// Callback for one socket. Invoked only on the event-loop thread that owns it.
class Channel {
public:
    virtual ~Channel() = default;
    virtual void on_accept() {}
    virtual void on_read() {}
    virtual void on_write() {}
};

class EventLoop {
public:
    explicit EventLoop(std::string name) : name_(std::move(name)) {
        ensure_winsock();
        const std::pair<SOCKET, SOCKET> ends = open_wakeup();
        wake_read_ = ends.first;
        wake_write_ = ends.second;
    }

    EventLoop(const EventLoop&) = delete;
    EventLoop& operator=(const EventLoop&) = delete;

    ~EventLoop() {
        close();
        join();
        close_wakeup();
    }

    const std::string& name() const { return name_; }

    void start() {
        if (!running_.load()) {
            throw std::logic_error("event loop closed");
        }
        if (thread_.joinable()) {
            throw std::logic_error("event loop already started");
        }
        thread_ = std::jthread([this] { run(); });
    }

    // Queues task and wakes select. Safe from any thread.
    void submit(std::function<void()> task) {
        {
            std::lock_guard lock(tasks_mu_);
            if (!running_.load()) {
                return;
            }
            tasks_.push_back(std::move(task));
        }
        wakeup();
    }

    void close() {
        running_.store(false);
        wakeup();
    }

    void join() {
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    // The following three run only on this loop's thread. add() owns fd afterwards.
    void add(SOCKET fd, Interest interest, std::shared_ptr<Channel> channel) {
        ensure_owner();
        set_nonblocking(fd);
        channels_.insert_or_assign(fd, Entry{interest, std::move(channel)});
    }

    void watch(SOCKET fd, Interest interest) {
        ensure_owner();
        auto it = channels_.find(fd);
        if (it == channels_.end()) {
            return;
        }
        it->second.interest = interest;
    }

    void remove(SOCKET fd) {
        ensure_owner();
        auto it = channels_.find(fd);
        if (it == channels_.end()) {
            return;
        }
        channels_.erase(it);
        ::closesocket(fd);
    }

    bool contains(SOCKET fd) const {
        ensure_owner();
        return channels_.contains(fd);
    }

private:
    struct Entry {
        Interest interest = Interest::none;
        std::shared_ptr<Channel> channel;
    };

    void run() {
        owner_ = std::this_thread::get_id();
        while (running_.load()) {
            fd_set readable;
            fd_set writable;
            FD_ZERO(&readable);
            FD_ZERO(&writable);
            FD_SET(wake_read_, &readable);
            for (const auto& [fd, entry] : channels_) {
                if (entry.interest == Interest::accept || entry.interest == Interest::read) {
                    FD_SET(fd, &readable);
                } else if (entry.interest == Interest::write) {
                    FD_SET(fd, &writable);
                }
            }

            // Blocks until the kernel reports a socket, or wakeup() sends a byte.
            const int ready = ::select(0, &readable, &writable, nullptr, nullptr);
            if (ready == SOCKET_ERROR) {
                const int err = ::WSAGetLastError();
                if (err == WSAEINTR) {
                    continue;
                }
                if (running_.load()) {
                    std::cerr << name_ << " select (" << err << ")\n";
                }
                break;
            }

            if (FD_ISSET(wake_read_, &readable)) {
                drain_wakeup();
            }
            run_tasks();
            if (!running_.load()) {
                break;
            }
            dispatch(readable, writable);
        }
        close_channels();
    }

    void run_tasks() {
        for (int guard = 0; guard < 1024; ++guard) {
            std::function<void()> task;
            {
                std::lock_guard lock(tasks_mu_);
                if (tasks_.empty()) {
                    return;
                }
                task = std::move(tasks_.front());
                tasks_.pop_front();
            }
            try {
                task();
            } catch (const std::exception& ex) {
                std::cerr << name_ << " task: " << ex.what() << '\n';
            }
        }
    }

    void dispatch(fd_set readable, fd_set writable) {
        struct Ready {
            SOCKET fd;
            bool can_read;
            bool can_write;
        };
        std::vector<Ready> ready;
        for (const auto& [fd, entry] : channels_) {
            const bool can_read = FD_ISSET(fd, &readable) != 0;
            const bool can_write = FD_ISSET(fd, &writable) != 0;
            if (can_read || can_write) {
                ready.push_back(Ready{fd, can_read, can_write});
            }
        }

        for (const Ready& item : ready) {
            auto it = channels_.find(item.fd);
            if (it == channels_.end()) {
                continue;
            }
            if (item.can_read && it->second.interest == Interest::accept) {
                it->second.channel->on_accept();
            }
            it = channels_.find(item.fd);
            if (it == channels_.end()) {
                continue;
            }
            if (item.can_read && it->second.interest == Interest::read) {
                it->second.channel->on_read();
            }
            it = channels_.find(item.fd);
            if (it == channels_.end()) {
                continue;
            }
            if (item.can_write && it->second.interest == Interest::write) {
                it->second.channel->on_write();
            }
        }
    }

    void ensure_owner() const {
        if (std::this_thread::get_id() != owner_) {
            throw std::logic_error(name_ + " socket operation off the event loop");
        }
    }

    void wakeup() {
        std::lock_guard lock(wake_mu_);
        if (wake_write_ == INVALID_SOCKET) {
            return;
        }
        const char byte = 1;
        const int sent = ::send(wake_write_, &byte, 1, 0);
        if (sent < 0 && ::WSAGetLastError() != WSAEWOULDBLOCK) {
            // The loop is already closing the pair.
        }
    }

    void drain_wakeup() {
        char buf[64];
        for (;;) {
            const int n = ::recv(wake_read_, buf, sizeof buf, 0);
            if (n <= 0) {
                break;
            }
        }
    }

    void close_channels() {
        std::vector<SOCKET> fds;
        fds.reserve(channels_.size());
        for (const auto& [fd, entry] : channels_) {
            (void)entry;
            fds.push_back(fd);
        }
        channels_.clear();
        for (SOCKET fd : fds) {
            ::closesocket(fd);
        }
    }

    void close_wakeup() {
        std::lock_guard lock(wake_mu_);
        if (wake_read_ != INVALID_SOCKET) {
            ::closesocket(wake_read_);
            wake_read_ = INVALID_SOCKET;
        }
        if (wake_write_ != INVALID_SOCKET) {
            ::closesocket(wake_write_);
            wake_write_ = INVALID_SOCKET;
        }
    }

    // select() has no cross-thread wake. A connected loopback pair is the wake socket:
    // the loop waits on the read end, and submit()/close() write one byte to the write end.
    static std::pair<SOCKET, SOCKET> open_wakeup() {
        const SOCKET listener = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (listener == INVALID_SOCKET) {
            throw_winsock("wakeup socket");
        }
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(0);
        if (::bind(listener, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
            ::closesocket(listener);
            throw_winsock("wakeup bind");
        }
        if (::listen(listener, 1) != 0) {
            ::closesocket(listener);
            throw_winsock("wakeup listen");
        }
        int len = sizeof addr;
        if (::getsockname(listener, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
            ::closesocket(listener);
            throw_winsock("wakeup getsockname");
        }

        const SOCKET writer = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (writer == INVALID_SOCKET) {
            ::closesocket(listener);
            throw_winsock("wakeup writer");
        }
        if (::connect(writer, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
            ::closesocket(writer);
            ::closesocket(listener);
            throw_winsock("wakeup connect");
        }
        const SOCKET reader = ::accept(listener, nullptr, nullptr);
        ::closesocket(listener);
        if (reader == INVALID_SOCKET) {
            ::closesocket(writer);
            throw_winsock("wakeup accept");
        }

        BOOL no_delay = TRUE;
        ::setsockopt(writer, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&no_delay), sizeof no_delay);
        try {
            set_nonblocking(reader);
            set_nonblocking(writer);
        } catch (...) {
            ::closesocket(reader);
            ::closesocket(writer);
            throw;
        }
        return {reader, writer};
    }

    std::string name_;
    std::atomic<bool> running_{true};
    std::mutex tasks_mu_;
    std::deque<std::function<void()>> tasks_;
    std::mutex wake_mu_;
    SOCKET wake_read_ = INVALID_SOCKET;
    SOCKET wake_write_ = INVALID_SOCKET;
    std::unordered_map<SOCKET, Entry> channels_;
    std::thread::id owner_{};
    std::jthread thread_;
};

}  // namespace reactor
