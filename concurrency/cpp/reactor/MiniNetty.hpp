#pragma once

// Master/slave server in Netty's shape, on top of EventLoop.
//
// The boss loop only accepts. Each accepted socket is handed round-robin to a worker
// loop, and that worker is the only thread that reads or writes it. Every worker has
// a private pool for slow business. The pool never touches a socket; it submits the
// reply back onto its worker loop.

#include "EventLoop.hpp"

#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <iostream>
#include <latch>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace reactor {

inline thread_local std::string business_thread_name = "event-loop";

// Fixed set of jthreads. shutdown() lets a queued task finish, then joins.
class BusinessPool {
public:
    BusinessPool(int worker_index, int thread_count) {
        for (int i = 0; i < thread_count; ++i) {
            std::string name = "worker-" + std::to_string(worker_index) + "-biz-" + std::to_string(i);
            threads_.emplace_back([this, name = std::move(name)](std::stop_token stop) {
                business_thread_name = name;
                for (;;) {
                    std::function<void()> task;
                    {
                        std::unique_lock lock(mu_);
                        cv_.wait(lock, stop, [&] { return stopped_ || !tasks_.empty(); });
                        if (tasks_.empty()) {
                            return;
                        }
                        task = std::move(tasks_.front());
                        tasks_.pop_front();
                    }
                    try {
                        task();
                    } catch (const std::exception& ex) {
                        std::cerr << business_thread_name << " task: " << ex.what() << '\n';
                    }
                }
            });
        }
    }

    BusinessPool(const BusinessPool&) = delete;
    BusinessPool& operator=(const BusinessPool&) = delete;

    ~BusinessPool() { shutdown(); }

    void execute(std::function<void()> task) {
        {
            std::lock_guard lock(mu_);
            if (stopped_) {
                return;
            }
            tasks_.push_back(std::move(task));
        }
        cv_.notify_one();
    }

    void shutdown() {
        {
            std::lock_guard lock(mu_);
            if (stopped_) {
                return;
            }
            stopped_ = true;
        }
        for (auto& thread : threads_) {
            if (thread.joinable()) {
                thread.request_stop();
            }
        }
        cv_.notify_all();
        for (auto& thread : threads_) {
            if (thread.joinable()) {
                thread.join();
            }
        }
    }

private:
    std::mutex mu_;
    std::condition_variable_any cv_;
    std::deque<std::function<void()>> tasks_;
    bool stopped_ = false;
    // Declared last so the threads join before the queue and mutex are destroyed.
    std::vector<std::jthread> threads_;
};

class MiniNetty {
public:
    MiniNetty(int worker_count, int business_threads_per_worker) {
        if (worker_count < 1 || business_threads_per_worker < 1) {
            throw std::invalid_argument("need at least one worker and one business thread");
        }
        for (int i = 0; i < worker_count; ++i) {
            workers_.push_back(std::make_unique<Worker>(i, business_threads_per_worker));
        }
        boss_ = std::make_unique<EventLoop>("boss");
    }

    MiniNetty(const MiniNetty&) = delete;
    MiniNetty& operator=(const MiniNetty&) = delete;

    ~MiniNetty() { close(); }

    void start() {
        for (auto& worker : workers_) {
            worker->loop->start();
        }
        boss_->start();
    }

    // Binds 127.0.0.1 on an ephemeral port and returns that port.
    int bind() {
        std::latch done{1};
        std::atomic<int> port{-1};
        boss_->submit([&] {
            try {
                port.store(listen());
            } catch (const std::exception& ex) {
                std::cerr << ex.what() << '\n';
            }
            done.count_down();
        });
        done.wait();
        if (port.load() < 0) {
            throw std::runtime_error("server did not bind");
        }
        return port.load();
    }

    void close() {
        if (closed_.exchange(true)) {
            return;
        }
        // Stop accepts first. Pools then finish any reply already queued, while the
        // worker loops are still running to perform the write. Then the loops exit.
        boss_->close();
        boss_->join();
        for (auto& worker : workers_) {
            worker->pool.shutdown();
        }
        for (auto& worker : workers_) {
            worker->loop->close();
            worker->loop->join();
        }
    }

private:
    struct Worker {
        std::unique_ptr<EventLoop> loop;
        BusinessPool pool;

        Worker(int index, int business_threads)
            : loop(std::make_unique<EventLoop>("worker-" + std::to_string(index))),
              pool(index, business_threads) {}
    };

    class AcceptChannel final : public Channel {
    public:
        AcceptChannel(MiniNetty* server, SOCKET fd) : server_(server), fd_(fd) {}

        void on_accept() override {
            const SOCKET client = ::accept(fd_, nullptr, nullptr);
            if (client == INVALID_SOCKET) {
                return;
            }
            BOOL no_delay = TRUE;
            ::setsockopt(client, IPPROTO_TCP, TCP_NODELAY,
                         reinterpret_cast<const char*>(&no_delay), sizeof no_delay);
            Worker* worker = server_->next_worker();
            // Register on the worker's loop, not the boss loop.
            worker->loop->submit([worker, client] {
                try {
                    auto connection = std::make_shared<Connection>(worker, client);
                    worker->loop->add(client, Interest::read, connection);
                } catch (const std::exception& ex) {
                    std::cerr << ex.what() << '\n';
                    ::closesocket(client);
                }
            });
        }

    private:
        MiniNetty* server_;
        SOCKET fd_;
    };

    // One connection, owned by a single worker loop. Read and write run here.
    // work() runs on that worker's pool.
    class Connection final : public Channel, public std::enable_shared_from_this<Connection> {
    public:
        Connection(Worker* worker, SOCKET fd) : worker_(worker), fd_(fd) {}

        void on_read() override {
            char buf[1024];
            const int n = ::recv(fd_, buf, sizeof buf, 0);
            if (n == 0) {
                close_connection();
                return;
            }
            if (n < 0) {
                if (::WSAGetLastError() == WSAEWOULDBLOCK) {
                    return;
                }
                close_connection();
                return;
            }
            // One read is the whole request, same as the Java demo. Copy the bytes
            // before the pool sees them, and stop watching until the reply is queued.
            std::string bytes(buf, buf + n);
            worker_->loop->watch(fd_, Interest::none);
            auto self = shared_from_this();
            worker_->pool.execute([self, bytes = std::move(bytes)] {
                try {
                    std::string out = work(bytes);
                    self->hand_back([self, out = std::move(out)] { self->begin_write(out); });
                } catch (const std::exception& ex) {
                    std::cerr << ex.what() << '\n';
                    self->hand_back([self] { self->close_connection(); });
                }
            });
        }

        void on_write() override {
            while (sent_ < outbound_.size()) {
                const int n = ::send(fd_, outbound_.data() + sent_,
                                      static_cast<int>(outbound_.size() - sent_), 0);
                if (n > 0) {
                    sent_ += static_cast<std::size_t>(n);
                    continue;
                }
                if (n < 0 && ::WSAGetLastError() == WSAEWOULDBLOCK) {
                    return;
                }
                close_connection();
                return;
            }
            outbound_.clear();
            sent_ = 0;
            worker_->loop->watch(fd_, Interest::read);
        }

    private:
        static std::string work(std::string text) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            std::cout << "business " << business_thread_name << " handled " << text << std::endl;
            for (char& ch : text) {
                ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
            }
            return text;
        }

        void begin_write(std::string out) {
            if (!worker_->loop->contains(fd_)) {
                return;
            }
            outbound_ = std::move(out);
            sent_ = 0;
            worker_->loop->watch(fd_, Interest::write);
        }

        void hand_back(std::function<void()> task) { worker_->loop->submit(std::move(task)); }

        void close_connection() { worker_->loop->remove(fd_); }

        Worker* worker_;
        SOCKET fd_ = INVALID_SOCKET;
        std::string outbound_;
        std::size_t sent_ = 0;
    };

    // Called only on the boss thread.
    Worker* next_worker() {
        Worker* worker = workers_[cursor_].get();
        cursor_ = (cursor_ + 1) % workers_.size();
        return worker;
    }

    int listen() {
        const SOCKET server = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (server == INVALID_SOCKET) {
            throw_winsock("socket");
        }
        try {
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            addr.sin_port = htons(0);
            if (::bind(server, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
                throw_winsock("bind");
            }
            if (::listen(server, 128) != 0) {
                throw_winsock("listen");
            }
            sockaddr_in bound{};
            int len = sizeof bound;
            if (::getsockname(server, reinterpret_cast<sockaddr*>(&bound), &len) != 0) {
                throw_winsock("getsockname");
            }
            boss_->add(server, Interest::accept, std::make_shared<AcceptChannel>(this, server));
            return ntohs(bound.sin_port);
        } catch (...) {
            ::closesocket(server);
            throw;
        }
    }

    std::unique_ptr<EventLoop> boss_;
    std::vector<std::unique_ptr<Worker>> workers_;
    std::size_t cursor_ = 0;
    std::atomic<bool> closed_{false};
};

}  // namespace reactor
