// Build (from this directory):
//   g++ -std=c++20 -pthread -O2 BoundedMPMCQueueDemo.cpp -o BoundedMPMCQueueDemo
//   cl /std:c++20 /EHsc /O2 BoundedMPMCQueueDemo.cpp

#include "BoundedMPMCQueue.hpp"

#include <atomic>
#include <chrono>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Pred>
void expect_eventually(Pred pred, std::chrono::milliseconds budget, const char* message) {
    const auto deadline = Clock::now() + budget;
    while (!pred()) {
        if (Clock::now() >= deadline) {
            throw std::runtime_error(message);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// request_stop() on destruction unblocks a put/take that was given this token.
struct Worker {
    std::stop_source stop;
    std::thread thread;

    ~Worker() {
        stop.request_stop();
        if (thread.joinable()) {
            thread.join();
        }
    }

    void join() {
        if (thread.joinable()) {
            thread.join();
        }
    }
};

void fifo_and_snapshot() {
    mpmc::BoundedMPMCQueue<int> queue(4);
    queue.put(1);
    queue.put(2);
    queue.put(3);
    check(queue.snapshot() == std::vector<int>({1, 2, 3}), "snapshot lost FIFO order");
    check(queue.remaining_capacity() == 1, "remaining capacity");
    check(queue.take() == 1 && queue.take() == 2 && queue.poll() == 3, "FIFO take/poll");
    check(!queue.poll().has_value() && queue.size() == 0, "poll on empty");
    check(queue.offer(9), "offer into empty queue");
    check(queue.take() == 9, "offered item missing");

    mpmc::BoundedMPMCQueue<int> wrapped(2);
    for (int i = 0; i < 10; ++i) {
        wrapped.put(i);
        check(wrapped.take() == i, "ring buffer wrap lost FIFO");
    }
}

void rejects_closed() {
    mpmc::BoundedMPMCQueue<int> queue(1);
    queue.put(1);
    queue.close();
    check(queue.remaining_capacity() == 0, "closed queue has no insert capacity");
    check(queue.take() == 1, "close must not drop buffered items");
    check(!queue.take().has_value(), "drained closed queue");
    bool threw = false;
    try {
        queue.put(2);
    } catch (const mpmc::QueueClosedError&) {
        threw = true;
    }
    check(threw, "put after close must fail");
    queue.close();
    check(queue.is_closed(), "is_closed");
}

void timeout_does_not_insert() {
    mpmc::BoundedMPMCQueue<int> queue(1);
    queue.put(1);
    check(!queue.offer(2), "non-blocking offer on a full queue");
    const auto start = Clock::now();
    const bool accepted = queue.offer_for(2, std::chrono::milliseconds(100));
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start);
    check(!accepted, "timed offer should time out");
    check(queue.size() == 1 && queue.snapshot() == std::vector<int>({1}), "timed-out offer inserted");
    check(elapsed.count() >= 80, "timed offer returned without waiting");
}

void close_unblocks_producer_and_consumer() {
    mpmc::BoundedMPMCQueue<int> full(1);
    full.put(1);
    std::atomic<bool> producer_rejected{false};
    std::exception_ptr producer_error;
    Worker producer;
    producer.thread = std::thread([&] {
        try {
            full.put(2, producer.stop.get_token());
        } catch (const mpmc::QueueClosedError&) {
            producer_rejected.store(true);
        } catch (...) {
            producer_error = std::current_exception();
        }
    });
    expect_eventually([&] { return full.blocked_producer_count() == 1; },
                      std::chrono::seconds(2), "producer did not park");
    full.close();
    producer.join();
    check(producer_error == nullptr, "blocked put failed unexpectedly");
    check(producer_rejected.load(), "close did not reject the blocked put");
    check(full.snapshot() == std::vector<int>({1}), "closed put must not insert");
    check(full.take() == 1 && !full.take().has_value(), "drain after rejected put");

    mpmc::BoundedMPMCQueue<int> empty(1);
    std::optional<int> taken = -1;
    std::exception_ptr consumer_error;
    Worker consumer;
    consumer.thread = std::thread([&] {
        try {
            taken = empty.take(consumer.stop.get_token());
        } catch (...) {
            consumer_error = std::current_exception();
        }
    });
    expect_eventually([&] { return empty.blocked_consumer_count() == 1; },
                      std::chrono::seconds(2), "consumer did not park");
    empty.close();
    consumer.join();
    check(consumer_error == nullptr, "blocked take failed unexpectedly");
    check(!taken.has_value(), "take should return nullopt after close");
}

void interrupt_does_not_corrupt_queue() {
    mpmc::BoundedMPMCQueue<int> queue(1);
    std::exception_ptr first_error;
    Worker first;
    first.thread = std::thread([&] {
        try {
            queue.take(first.stop.get_token());
        } catch (const mpmc::QueueInterruptedError&) {
            // leave the queue usable for the other waiter
        } catch (...) {
            first_error = std::current_exception();
        }
    });
    std::optional<int> second_result;
    std::exception_ptr second_error;
    Worker second;
    second.thread = std::thread([&] {
        try {
            second_result = queue.take(second.stop.get_token());
        } catch (...) {
            second_error = std::current_exception();
        }
    });

    expect_eventually([&] { return queue.blocked_consumer_count() == 2; },
                      std::chrono::seconds(2), "consumers did not park");
    first.stop.request_stop();
    first.join();
    check(first_error == nullptr, "interrupted take failed unexpectedly");

    queue.put(42);
    second.join();
    check(second_error == nullptr, "second consumer failed");
    check(second_result == 42, "item lost after interrupt");
    check(queue.size() == 0, "queue not empty after delivery");
}

void capacity_one_mpmc() {
    mpmc::BoundedMPMCQueue<int> queue(1);
    constexpr int kProducers = 3;
    constexpr int kPerProducer = 200;
    std::atomic<int> consumed{0};
    std::atomic<int> producers_done{0};
    std::atomic<int> consumers_done{0};

    std::vector<std::unique_ptr<Worker>> producers;
    producers.reserve(kProducers);
    for (int id = 0; id < kProducers; ++id) {
        auto worker = std::make_unique<Worker>();
        const auto token = worker->stop.get_token();
        worker->thread = std::thread([&, id, token] {
            try {
                for (int i = 0; i < kPerProducer; ++i) {
                    queue.put(id * kPerProducer + i, token);
                }
            } catch (const mpmc::QueueInterruptedError&) {
            } catch (const mpmc::QueueClosedError&) {
            }
            producers_done.fetch_add(1);
        });
        producers.push_back(std::move(worker));
    }

    std::vector<std::unique_ptr<Worker>> consumers;
    consumers.reserve(2);
    for (int c = 0; c < 2; ++c) {
        auto worker = std::make_unique<Worker>();
        const auto token = worker->stop.get_token();
        worker->thread = std::thread([&, token] {
            try {
                while (true) {
                    std::optional<int> value = queue.take(token);
                    if (!value.has_value()) {
                        break;
                    }
                    consumed.fetch_add(1);
                }
            } catch (const mpmc::QueueInterruptedError&) {
            } catch (const mpmc::QueueClosedError&) {
            }
            consumers_done.fetch_add(1);
        });
        consumers.push_back(std::move(worker));
    }

    expect_eventually([&] { return producers_done.load() == kProducers; },
                      std::chrono::seconds(10), "capacity-1 producers deadlocked");
    queue.close();
    expect_eventually([&] { return consumers_done.load() == 2; },
                      std::chrono::seconds(10), "capacity-1 consumers deadlocked");
    for (auto& worker : producers) {
        worker->join();
    }
    for (auto& worker : consumers) {
        worker->join();
    }
    check(consumed.load() == kProducers * kPerProducer, "capacity-1 lost or duplicated items");
}

void stress() {
    constexpr int kCapacity = 8;
    constexpr int kProducers = 4;
    constexpr int kConsumers = 4;
    constexpr int kItemsPerProducer = 2500;

    mpmc::BoundedMPMCQueue<int> queue(kCapacity);
    std::atomic<int> produced{0};
    std::atomic<int> producers_done{0};
    std::atomic<int> consumers_done{0};
    std::mutex received_mutex;
    std::vector<int> received;
    received.reserve(kProducers * kItemsPerProducer);

    const auto start = Clock::now();
    std::vector<std::unique_ptr<Worker>> producers;
    producers.reserve(kProducers);
    for (int id = 0; id < kProducers; ++id) {
        auto worker = std::make_unique<Worker>();
        const auto token = worker->stop.get_token();
        worker->thread = std::thread([&, id, token] {
            try {
                for (int i = 0; i < kItemsPerProducer; ++i) {
                    queue.put(id * kItemsPerProducer + i, token);
                    produced.fetch_add(1);
                }
            } catch (const mpmc::QueueInterruptedError&) {
            } catch (const mpmc::QueueClosedError&) {
            }
            producers_done.fetch_add(1);
        });
        producers.push_back(std::move(worker));
    }

    std::vector<std::unique_ptr<Worker>> consumers;
    consumers.reserve(kConsumers);
    for (int c = 0; c < kConsumers; ++c) {
        auto worker = std::make_unique<Worker>();
        const auto token = worker->stop.get_token();
        worker->thread = std::thread([&, token] {
            try {
                while (true) {
                    std::optional<int> value = queue.take(token);
                    if (!value.has_value()) {
                        break;
                    }
                    std::lock_guard lock(received_mutex);
                    received.push_back(*value);
                }
            } catch (const mpmc::QueueInterruptedError&) {
            } catch (const mpmc::QueueClosedError&) {
            }
            consumers_done.fetch_add(1);
        });
        consumers.push_back(std::move(worker));
    }

    expect_eventually([&] { return producers_done.load() == kProducers; },
                      std::chrono::seconds(30), "stress producers deadlocked");
    queue.close();
    expect_eventually([&] { return consumers_done.load() == kConsumers; },
                      std::chrono::seconds(30), "stress consumers deadlocked");
    for (auto& worker : producers) {
        worker->join();
    }
    for (auto& worker : consumers) {
        worker->join();
    }

    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
    const int expected = kProducers * kItemsPerProducer;
    std::unordered_set<int> unique(received.begin(), received.end());
    check(static_cast<int>(received.size()) == expected &&
              static_cast<int>(unique.size()) == expected,
          "stress lost or duplicated items");
    check(produced.load() == expected, "stress producer count");
    std::cout << "stress ok in " << ms << " ms: " << expected << " items\n";
}

}  // namespace

int main() {
    try {
        fifo_and_snapshot();
        rejects_closed();
        timeout_does_not_insert();
        close_unblocks_producer_and_consumer();
        interrupt_does_not_corrupt_queue();
        capacity_one_mpmc();
        std::cout << "self-check ok\n";
        stress();
    } catch (const std::exception& ex) {
        std::cerr << "failed: " << ex.what() << '\n';
        return 1;
    }
    return 0;
}
