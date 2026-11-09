#pragma once

#include <atomic>
#include <chrono>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <utility>
#include <vector>

namespace mpmc {

class QueueClosedError : public std::runtime_error {
public:
    QueueClosedError() : std::runtime_error("queue closed") {}
};

class QueueInterruptedError : public std::runtime_error {
public:
    QueueInterruptedError() : std::runtime_error("queue wait interrupted") {}
};

// Thread-safe multi-producer, multi-consumer bounded queue.
//
// One mutex guards the ring buffer. Producers wait on not_full and consumers
// wait on not_empty, so there is no second lock to order incorrectly. Waiters
// block in the condition variable instead of spinning.
//
// close() wakes every waiter, rejects later inserts, and lets consumers drain
// items already buffered. take()/poll() then return std::nullopt. Do not put
// and take on the same thread: a full or empty queue parks that thread waiting
// for a counterpart that cannot run.
//
// std::mutex is not FIFO. A barging thread can be scheduled ahead of an older
// waiter, but a full or empty queue still parks waiters, so this is not a
// busy-wait and it does not deadlock.
template <typename T>
class BoundedMPMCQueue {
public:
    using Clock = std::chrono::steady_clock;

    explicit BoundedMPMCQueue(std::size_t capacity) : capacity_(capacity), buffer_(capacity) {
        if (capacity == 0) {
            throw std::invalid_argument("capacity must be positive");
        }
    }

    BoundedMPMCQueue(const BoundedMPMCQueue&) = delete;
    BoundedMPMCQueue& operator=(const BoundedMPMCQueue&) = delete;

    std::size_t capacity() const { return capacity_; }

    bool is_closed() const { return closed_.load(std::memory_order_acquire); }

    // Blocks until the item is inserted. Throws QueueClosedError if close()
    // wins, or QueueInterruptedError if stop is requested first.
    void put(T item, std::stop_token stop = {}) {
        std::unique_lock lock(mutex_);
        if (!await_space(lock, std::nullopt, stop)) {
            throw QueueClosedError();
        }
        if (stop.stop_requested()) {
            not_full_.notify_one();
            throw QueueInterruptedError();
        }
        enqueue(std::move(item));
    }

    // Inserts immediately when there is room.
    // Returns false if the queue is full. Throws QueueClosedError if closed.
    bool offer(T item, std::stop_token stop = {}) {
        return offer_for(std::move(item), std::chrono::nanoseconds::zero(), std::move(stop));
    }

    // Returns false if the timeout elapses while the queue is still full.
    bool offer_for(T item, std::chrono::nanoseconds timeout, std::stop_token stop = {}) {
        if (timeout < std::chrono::nanoseconds::zero()) {
            timeout = std::chrono::nanoseconds::zero();
        }
        std::unique_lock lock(mutex_);
        const auto deadline = Clock::now() + timeout;
        if (!await_space(lock, deadline, stop)) {
            if (closed_.load(std::memory_order_relaxed)) {
                throw QueueClosedError();
            }
            return false;
        }
        if (stop.stop_requested()) {
            not_full_.notify_one();
            throw QueueInterruptedError();
        }
        enqueue(std::move(item));
        return true;
    }

    // Blocks until an item is available, or the queue is closed and empty.
    std::optional<T> take(std::stop_token stop = {}) {
        std::unique_lock lock(mutex_);
        return await_item(lock, std::nullopt, stop);
    }

    std::optional<T> poll(std::stop_token stop = {}) {
        return poll_for(std::chrono::nanoseconds::zero(), std::move(stop));
    }

    // nullopt means the wait timed out, or the queue is closed and drained.
    // is_closed() distinguishes those two results.
    std::optional<T> poll_for(std::chrono::nanoseconds timeout, std::stop_token stop = {}) {
        if (timeout < std::chrono::nanoseconds::zero()) {
            timeout = std::chrono::nanoseconds::zero();
        }
        std::unique_lock lock(mutex_);
        return await_item(lock, Clock::now() + timeout, stop);
    }

    // Rejects future inserts and wakes every blocked producer and consumer.
    // Items already buffered can still be taken. Idempotent.
    void close() {
        std::lock_guard lock(mutex_);
        if (closed_.exchange(true, std::memory_order_release)) {
            return;
        }
        // notify_one() would leave every waiter but one blocked.
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    std::size_t size() const {
        std::lock_guard lock(mutex_);
        return count_;
    }

    // Space still available for inserts. Zero after close().
    std::size_t remaining_capacity() const {
        std::lock_guard lock(mutex_);
        return closed_.load(std::memory_order_relaxed) ? 0 : capacity_ - count_;
    }

    std::size_t blocked_producer_count() const {
        std::lock_guard lock(mutex_);
        return blocked_producers_;
    }

    std::size_t blocked_consumer_count() const {
        std::lock_guard lock(mutex_);
        return blocked_consumers_;
    }

    // Consistent point-in-time copy, in FIFO order. T must be copyable.
    template <class U = T>
    std::vector<U> snapshot() const
        requires std::copy_constructible<U>
    {
        std::lock_guard lock(mutex_);
        std::vector<U> out;
        out.reserve(count_);
        for (std::size_t i = 0; i < count_; ++i) {
            const std::size_t index = (head_ + i) % capacity_;
            //out.push_back(*buffer_[index]);
            out.push_back(buffer_[index].value());
        }
        return out;
    }

private:
    struct Parked {
        std::size_t& count;
        explicit Parked(std::size_t& count) : count(count) { ++count; }
        ~Parked() { --count; }
        Parked(const Parked&) = delete;
        Parked& operator=(const Parked&) = delete;
    };

    // Returns false if closed, or if deadline is set and the wait timed out.
    bool await_space(std::unique_lock<std::mutex>& lock,
                     std::optional<Clock::time_point> deadline,
                     std::stop_token stop) {
        const auto has_space = [&] {
            return count_ != capacity_ || closed_.load(std::memory_order_relaxed);
        };
        while (count_ == capacity_ && !closed_.load(std::memory_order_relaxed)) {
            if (deadline && Clock::now() >= *deadline) {
                return false;
            }
            if (stop.stop_requested()) {
                throw QueueInterruptedError();
            }
            Parked parked(blocked_producers_);
            // libstdc++ only provides the stop_token overloads that take a predicate.
            if (!deadline) {
                if (stop.stop_possible()) {
                    not_full_.wait(lock, stop, has_space);
                } else {
                    not_full_.wait(lock, has_space);
                }
            } else if (stop.stop_possible()) {
                not_full_.wait_until(lock, stop, *deadline, has_space);
            } else {
                not_full_.wait_until(lock, *deadline, has_space);
            }
        }
        return !closed_.load(std::memory_order_relaxed);
    }

    std::optional<T> await_item(std::unique_lock<std::mutex>& lock,
                                std::optional<Clock::time_point> deadline,
                                std::stop_token stop) {
        const auto has_item = [&] {
            return count_ != 0 || closed_.load(std::memory_order_relaxed);
        };
        while (count_ == 0 && !closed_.load(std::memory_order_relaxed)) {
            if (deadline && Clock::now() >= *deadline) {
                return std::nullopt;
            }
            if (stop.stop_requested()) {
                throw QueueInterruptedError();
            }
            Parked parked(blocked_consumers_);
            // libstdc++ only provides the stop_token overloads that take a predicate.
            if (!deadline) {
                if (stop.stop_possible()) {
                    not_empty_.wait(lock, stop, has_item);
                } else {
                    not_empty_.wait(lock, has_item);
                }
            } else if (stop.stop_possible()) {
                not_empty_.wait_until(lock, stop, *deadline, has_item);
            } else {
                not_empty_.wait_until(lock, *deadline, has_item);
            }
        }
        if (count_ == 0) {
            return std::nullopt;
        }
        // This waiter may have consumed the only wakeup. Pass it on before leaving.
        if (stop.stop_requested()) {
            not_empty_.notify_one();
            throw QueueInterruptedError();
        }
        return dequeue();
    }

    void enqueue(T item) {
        buffer_[tail_].emplace(std::move(item));
        tail_ = (tail_ + 1) % capacity_;
        ++count_;
        // One insert can satisfy one waiting consumer.
        not_empty_.notify_one();
    }

    T dequeue() {
        T item = std::move(*buffer_[head_]);
        buffer_[head_].reset();
        head_ = (head_ + 1) % capacity_;
        --count_;
        // One removal frees one slot for a waiting producer.
        not_full_.notify_one();
        return item;
    }

    const std::size_t capacity_;
    std::vector<std::optional<T>> buffer_;
    std::size_t head_ = 0;
    std::size_t tail_ = 0;
    std::size_t count_ = 0;
    std::size_t blocked_producers_ = 0;
    std::size_t blocked_consumers_ = 0;

    mutable std::mutex mutex_;
    std::condition_variable_any not_empty_;
    std::condition_variable_any not_full_;
    std::atomic<bool> closed_{false};
};

}  // namespace mpmc
