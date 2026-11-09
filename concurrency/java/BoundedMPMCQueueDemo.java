import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Checks shutdown, timeout, interrupt, and FIFO behavior, then runs a small MPMC stress load.
 */
public final class BoundedMPMCQueueDemo {

    private static final int CAPACITY = 8;
    private static final int PRODUCERS = 4;
    private static final int CONSUMERS = 4;
    private static final int ITEMS_PER_PRODUCER = 2_500;

    public static void main(String[] args) throws InterruptedException {
        selfCheck();
        stress();
    }

    private static void selfCheck() throws InterruptedException {
        fifoAndSnapshot();
        rejectsNullAndClosed();
        timeoutDoesNotInsert();
        closeUnblocksProducerAndConsumer();
        interruptDoesNotCorruptQueue();
        capacityOneMpmc();
        System.out.println("self-check ok");
    }

    private static void fifoAndSnapshot() throws InterruptedException {
        BoundedMPMCQueue<Integer> queue = new BoundedMPMCQueue<>(4);
        queue.put(1);
        queue.put(2);
        queue.put(3);
        check(queue.snapshot().equals(List.of(1, 2, 3)), "snapshot lost FIFO order");
        check(queue.remainingCapacity() == 1, "remaining capacity");
        check(queue.take() == 1 && queue.take() == 2 && queue.poll() == 3, "FIFO take/poll");
        check(queue.poll() == null && queue.size() == 0, "poll on empty");
        check(queue.offer(9), "offer into empty queue");
        check(queue.take() == 9, "offered item missing");

        BoundedMPMCQueue<Integer> wrapped = new BoundedMPMCQueue<>(2);
        for (int i = 0; i < 10; i++) {
            wrapped.put(i);
            check(wrapped.take() == i, "ring buffer wrap lost FIFO at " + i);
        }
    }

    private static void rejectsNullAndClosed() throws InterruptedException {
        BoundedMPMCQueue<String> queue = new BoundedMPMCQueue<>(1, true);
        check(queue.isFair(), "fair lock requested");
        boolean threw = false;
        try {
            queue.put(null);
        } catch (NullPointerException expected) {
            threw = true;
        }
        check(threw, "null item must be rejected");

        queue.put("a");
        queue.close();
        check(queue.remainingCapacity() == 0, "closed queue has no insert capacity");
        check(queue.take().equals("a"), "close must not drop buffered items");
        check(queue.take() == null, "drained closed queue");
        threw = false;
        try {
            queue.put("b");
        } catch (IllegalStateException expected) {
            threw = true;
        }
        check(threw, "put after close must fail");
        queue.close();
        check(queue.isClosed(), "isClosed");
    }

    private static void timeoutDoesNotInsert() throws InterruptedException {
        BoundedMPMCQueue<Integer> queue = new BoundedMPMCQueue<>(1);
        queue.put(1);
        check(!queue.offer(2), "non-blocking offer on a full queue");
        long start = System.nanoTime();
        boolean accepted = queue.offer(2, 100, TimeUnit.MILLISECONDS);
        long elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - start);
        check(!accepted, "timed offer should time out");
        check(queue.size() == 1 && queue.snapshot().equals(List.of(1)), "timed-out offer inserted");
        check(elapsedMs >= 80, "timed offer returned without waiting");
    }

    private static void closeUnblocksProducerAndConsumer() throws InterruptedException {
        BoundedMPMCQueue<Integer> full = new BoundedMPMCQueue<>(1);
        full.put(1);
        AtomicReference<Throwable> producerFailure = new AtomicReference<>();
        Thread producer = new Thread(() -> {
            try {
                full.put(2);
                producerFailure.set(new AssertionError("blocked put accepted an item after close"));
            } catch (IllegalStateException expected) {
                // unblocked by close while the queue was still full
            } catch (InterruptedException e) {
                producerFailure.set(e);
            }
        }, "blocked-producer");
        start(producer);
        awaitParked(producer);
        full.close();
        joinOrFail(producer, "close did not unblock a full-queue put");
        check(producerFailure.get() == null, String.valueOf(producerFailure.get()));
        check(full.snapshot().equals(List.of(1)), "closed put must not insert");
        check(full.take() == 1 && full.take() == null, "drain after rejected put");

        BoundedMPMCQueue<Integer> empty = new BoundedMPMCQueue<>(1);
        AtomicReference<Integer> taken = new AtomicReference<>(-1);
        Thread consumer = new Thread(() -> {
            try {
                taken.set(empty.take());
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }, "blocked-consumer");
        start(consumer);
        awaitParked(consumer);
        empty.close();
        joinOrFail(consumer, "close did not unblock an empty-queue take");
        check(taken.get() == null, "take should return null after close");
    }

    private static void interruptDoesNotCorruptQueue() throws InterruptedException {
        BoundedMPMCQueue<Integer> queue = new BoundedMPMCQueue<>(1);
        Thread first = new Thread(() -> {
            try {
                queue.take();
            } catch (InterruptedException expected) {
                // leave the queue usable for the other waiter
            }
        }, "interrupted-consumer");
        AtomicReference<Integer> secondResult = new AtomicReference<>();
        Thread second = new Thread(() -> {
            try {
                secondResult.set(queue.take());
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }, "surviving-consumer");
        start(first);
        start(second);
        awaitParked(first);
        awaitParked(second);
        first.interrupt();
        joinOrFail(first, "interrupt did not unblock take");

        queue.put(42);
        joinOrFail(second, "second consumer stuck after the first was interrupted");
        check(secondResult.get() != null && secondResult.get() == 42, "item lost after interrupt");
        check(queue.size() == 0, "queue not empty after delivery");
    }

    private static void capacityOneMpmc() throws InterruptedException {
        BoundedMPMCQueue<Integer> queue = new BoundedMPMCQueue<>(1, true);
        int producers = 3;
        int perProducer = 200;
        AtomicInteger consumed = new AtomicInteger();
        CountDownLatch producersDone = new CountDownLatch(producers);
        CountDownLatch consumersDone = new CountDownLatch(2);

        for (int p = 0; p < producers; p++) {
            int id = p;
            Thread t = new Thread(() -> {
                try {
                    for (int i = 0; i < perProducer; i++) {
                        queue.put(id * perProducer + i);
                    }
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                } finally {
                    producersDone.countDown();
                }
            });
            start(t);
        }
        for (int c = 0; c < 2; c++) {
            Thread t = new Thread(() -> {
                try {
                    while (true) {
                        Integer value = queue.take();
                        if (value == null) {
                            break;
                        }
                        consumed.incrementAndGet();
                    }
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                } finally {
                    consumersDone.countDown();
                }
            });
            start(t);
        }
        check(producersDone.await(10, TimeUnit.SECONDS), "capacity-1 producers deadlocked");
        queue.close();
        check(consumersDone.await(10, TimeUnit.SECONDS), "capacity-1 consumers deadlocked");
        check(consumed.get() == producers * perProducer, "capacity-1 lost or duplicated items");
    }

    private static void stress() throws InterruptedException {
        BoundedMPMCQueue<Integer> queue = new BoundedMPMCQueue<>(CAPACITY);
        AtomicInteger produced = new AtomicInteger();
        List<Integer> received = new ArrayList<>();

        CountDownLatch producersDone = new CountDownLatch(PRODUCERS);
        CountDownLatch consumersDone = new CountDownLatch(CONSUMERS);
        Object receivedLock = new Object();

        long start = System.nanoTime();

        for (int p = 0; p < PRODUCERS; p++) {
            final int producerId = p;
            Thread t = new Thread(() -> {
                try {
                    for (int i = 0; i < ITEMS_PER_PRODUCER; i++) {
                        queue.put(producerId * ITEMS_PER_PRODUCER + i);
                        produced.incrementAndGet();
                    }
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                } finally {
                    producersDone.countDown();
                }
            }, "producer-" + p);
            start(t);
        }

        for (int c = 0; c < CONSUMERS; c++) {
            Thread t = new Thread(() -> {
                try {
                    while (true) {
                        Integer value = queue.take();
                        if (value == null) {
                            break;
                        }
                        synchronized (receivedLock) {
                            received.add(value);
                        }
                    }
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                } finally {
                    consumersDone.countDown();
                }
            }, "consumer-" + c);
            start(t);
        }

        check(producersDone.await(30, TimeUnit.SECONDS), "stress producers deadlocked");
        queue.close();
        check(consumersDone.await(30, TimeUnit.SECONDS), "stress consumers deadlocked");

        long ms = (System.nanoTime() - start) / 1_000_000L;
        int expected = PRODUCERS * ITEMS_PER_PRODUCER;
        int unique;
        synchronized (receivedLock) {
            unique = new HashSet<>(received).size();
            check(received.size() == expected && unique == expected, "stress lost or duplicated items");
        }
        check(produced.get() == expected, "stress producer count");
        System.out.printf("stress ok in %d ms: %d items%n", ms, expected);
    }

    private static void start(Thread thread) {
        thread.setDaemon(true);
        thread.start();
    }

    private static void awaitParked(Thread thread) throws InterruptedException {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2);
        while (thread.getState() != Thread.State.WAITING && System.nanoTime() < deadline) {
            Thread.sleep(1);
        }
        check(thread.getState() == Thread.State.WAITING, thread.getName() + " did not park");
    }

    private static void joinOrFail(Thread thread, String message) throws InterruptedException {
        thread.join(2_000);
        if (thread.isAlive()) {
            thread.interrupt();
            thread.join(500);
            throw new AssertionError(message);
        }
    }

    private static void check(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }
}
