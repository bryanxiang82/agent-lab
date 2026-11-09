import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.Condition;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Thread-safe multi-producer, multi-consumer bounded queue.
 *
 * <p>One {@link ReentrantLock} guards the ring buffer, with separate {@code notEmpty} and
 * {@code notFull} conditions. Producers and consumers never take two locks, so lock-order
 * deadlock does not arise. Threads that find the queue full or empty park on a condition
 * ({@link Condition#await} / {@link Condition#awaitNanos}) instead of spinning.
 *
 * <p>Call {@link #close()} when production is finished. Close unblocks every waiter, rejects
 * further inserts, and lets consumers drain what is already buffered. A waiting {@code take}
 * or {@code poll} then returns {@code null}. Null elements are not allowed, so {@code null} is
 * only the end-of-stream / timeout signal.
 *
 * <p>Do not {@code put} and {@code take} on the same thread: a full or empty queue will park
 * that thread waiting for a counterpart that cannot run.
 */
public final class BoundedMPMCQueue<E> {

    private final Object[] buffer;
    private final int capacity;
    private int head;
    private int tail;
    private int count;

    private final ReentrantLock lock;
    private final Condition notEmpty;
    private final Condition notFull;

    /** Published by {@link #close()} for lock-free {@link #isClosed()} readers. */
    private volatile boolean closed;

    public BoundedMPMCQueue(int capacity) {
        this(capacity, false);
    }

    /**
     * @param fair {@code true} grants the lock in FIFO order so a barging producer cannot
     *     starve a consumer under sustained contention. Unfair mode is faster and still
     *     deadlock-free; waiters park instead of spinning in either mode.
     */
    public BoundedMPMCQueue(int capacity, boolean fair) {
        if (capacity <= 0) {
            throw new IllegalArgumentException("capacity must be positive: " + capacity);
        }
        this.capacity = capacity;
        this.buffer = new Object[capacity];
        this.lock = new ReentrantLock(fair);
        this.notEmpty = lock.newCondition();
        this.notFull = lock.newCondition();
    }

    public int capacity() {
        return capacity;
    }

    public boolean isFair() {
        return lock.isFair();
    }

    public boolean isClosed() {
        return closed;
    }

    /**
     * Blocks until the item is inserted.
     *
     * @throws IllegalStateException if the queue is closed before the item is accepted
     */
    public void put(E item) throws InterruptedException {
        Objects.requireNonNull(item, "item");
        lock.lockInterruptibly();
        try {
            if (!awaitSpace(false, 0L)) {
                throw closedException();
            }
            enqueue(item);
        } finally {
            lock.unlock();
        }
    }

    /**
     * Inserts immediately if there is room.
     *
     * @return {@code false} if the queue is full
     * @throws IllegalStateException if the queue is closed
     */
    public boolean offer(E item) throws InterruptedException {
        return offer(item, 0L, TimeUnit.NANOSECONDS);
    }

    /**
     * Inserts, waiting up to the given timeout for space.
     *
     * @return {@code false} if the timeout elapses while the queue is still full
     * @throws IllegalStateException if the queue is closed
     * @throws InterruptedException if the thread is interrupted while waiting
     */
    public boolean offer(E item, long timeout, TimeUnit unit) throws InterruptedException {
        Objects.requireNonNull(item, "item");
        Objects.requireNonNull(unit, "unit");
        long nanos = unit.toNanos(timeout);
        lock.lockInterruptibly();
        try {
            if (!awaitSpace(true, nanos)) {
                if (closed) {
                    throw closedException();
                }
                return false;
            }
            enqueue(item);
            return true;
        } finally {
            lock.unlock();
        }
    }

    /**
     * Blocks until an element is available, or the queue is closed and empty.
     *
     * @return the next element, or {@code null} if closed and drained
     */
    public E take() throws InterruptedException {
        lock.lockInterruptibly();
        try {
            return awaitItem(false, 0L);
        } finally {
            lock.unlock();
        }
    }

    /**
     * Returns an element immediately if one is present.
     *
     * @return the next element, or {@code null} if empty or closed and drained
     */
    public E poll() throws InterruptedException {
        return poll(0L, TimeUnit.NANOSECONDS);
    }

    /**
     * Waits up to the given timeout for an element.
     *
     * @return the next element, or {@code null} on timeout or when closed and drained.
     *     After a {@code null} result, {@link #isClosed()} distinguishes shutdown from timeout.
     */
    public E poll(long timeout, TimeUnit unit) throws InterruptedException {
        Objects.requireNonNull(unit, "unit");
        long nanos = unit.toNanos(timeout);
        lock.lockInterruptibly();
        try {
            return awaitItem(true, nanos);
        } finally {
            lock.unlock();
        }
    }

    /**
     * Rejects future inserts and wakes every blocked producer and consumer.
     * Items already buffered can still be taken. Idempotent.
     */
    public void close() {
        lock.lock();
        try {
            if (closed) {
                return;
            }
            closed = true;
            // signal() would leave every waiter but one parked forever.
            notEmpty.signalAll();
            notFull.signalAll();
        } finally {
            lock.unlock();
        }
    }

    public int size() {
        lock.lock();
        try {
            return count;
        } finally {
            lock.unlock();
        }
    }

    /** Space still available for inserts. Zero after {@link #close()}. */
    public int remainingCapacity() {
        lock.lock();
        try {
            return closed ? 0 : capacity - count;
        } finally {
            lock.unlock();
        }
    }

    /** Consistent point-in-time copy of the buffered items, in FIFO order. */
    public List<E> snapshot() {
        lock.lock();
        try {
            List<E> out = new ArrayList<>(count);
            for (int i = 0; i < count; i++) {
                int idx = (head + i) % capacity;
                out.add(elementAt(idx));
            }
            return out;
        } finally {
            lock.unlock();
        }
    }

    /**
     * @return {@code false} if closed, or if {@code timed} and the wait timed out
     */
    private boolean awaitSpace(boolean timed, long nanos) throws InterruptedException {
        while (count == capacity && !closed) {
            if (!timed) {
                notFull.await();
            } else if (nanos <= 0L) {
                return false;
            } else {
                nanos = notFull.awaitNanos(nanos);
            }
        }
        return !closed;
    }

    private E awaitItem(boolean timed, long nanos) throws InterruptedException {
        while (count == 0 && !closed) {
            if (!timed) {
                notEmpty.await();
            } else if (nanos <= 0L) {
                return null;
            } else {
                nanos = notEmpty.awaitNanos(nanos);
            }
        }
        if (count == 0) {
            return null;
        }
        return dequeue();
    }

    private void enqueue(E item) {
        buffer[tail] = item;
        tail = (tail + 1) % capacity;
        count++;
        // One insert can satisfy one waiting consumer.
        notEmpty.signal();
    }

    private E dequeue() {
        E item = elementAt(head);
        buffer[head] = null;
        head = (head + 1) % capacity;
        count--;
        // One removal frees one slot for a waiting producer.
        notFull.signal();
        return item;
    }

    @SuppressWarnings("unchecked")
    private E elementAt(int index) {
        return (E) buffer[index];
    }

    private static IllegalStateException closedException() {
        return new IllegalStateException("queue closed");
    }
}
