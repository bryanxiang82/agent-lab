package reactor;

import java.io.IOException;
import java.nio.channels.ClosedSelectorException;
import java.nio.channels.SelectableChannel;
import java.nio.channels.SelectionKey;
import java.nio.channels.Selector;
import java.util.Iterator;
import java.util.PriorityQueue;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.TimeUnit;

/**
 * Single-threaded reactor.
 *
 * <p>{@link Selector} waits until a channel is ready or a timer is due. The loop then runs the
 * attached {@link Handler} on this same thread. Other threads enqueue work with {@link #submit}
 * and {@link #schedule}; both wake the selector instead of blocking it.
 */
public final class EventLoop implements Runnable {
    private final Selector selector;
    private final ConcurrentLinkedQueue<Runnable> tasks = new ConcurrentLinkedQueue<>();
    private final PriorityQueue<TimedTask> timers = new PriorityQueue<>();
    private final Thread thread;
    private volatile boolean running = true;

    public EventLoop() throws IOException {
        this("reactor");
    }

    /** @param name reactor thread name, so a boss and its workers can be told apart */
    public EventLoop(String name) throws IOException {
        this.selector = Selector.open();
        this.thread = new Thread(this, name);
    }

    public void start() {
        thread.start();
    }

    /** Runs {@code task} on the reactor thread. */
    public void submit(Runnable task) {
        tasks.add(task);
        selector.wakeup();
    }

    /** Runs {@code task} on the reactor thread after {@code delay}. */
    public void schedule(Runnable task, long delay, TimeUnit unit) {
        long due = System.nanoTime() + unit.toNanos(delay);
        submit(() -> timers.add(new TimedTask(due, task)));
    }

    /**
     * Registers {@code channel} for {@code ops}. Must run on the reactor thread
     * (call it from {@link #submit}).
     */
    public SelectionKey register(SelectableChannel channel, int ops, Handler handler) throws IOException {
        channel.configureBlocking(false);
        return channel.register(selector, ops, handler);
    }

    public void close() {
        running = false;
        selector.wakeup();
    }

    public void join() throws InterruptedException {
        thread.join();
    }

    @Override
    public void run() {
        try {
            while (running) {
                selector.select(nextTimeoutMillis());
                runTasks();
                if (!running) {
                    break;
                }
                runTimers();
                dispatch();
            }
        } catch (ClosedSelectorException ignored) {
            // close() won the race with select
        } catch (IOException e) {
            e.printStackTrace(System.err);
        } finally {
            closeChannels();
        }
    }

    private void runTasks() {
        Runnable task;
        int guard = 0;
        while (guard++ < 1_024 && (task = tasks.poll()) != null) {
            try {
                task.run();
            } catch (RuntimeException e) {
                e.printStackTrace(System.err);
            }
        }
    }

    private void runTimers() {
        long now = System.nanoTime();
        TimedTask next;
        while ((next = timers.peek()) != null && next.dueNanos <= now) {
            timers.poll();
            try {
                next.task.run();
            } catch (RuntimeException e) {
                e.printStackTrace(System.err);
            }
        }
    }

    private void dispatch() {
        Iterator<SelectionKey> keys = selector.selectedKeys().iterator();
        while (keys.hasNext()) {
            SelectionKey key = keys.next();
            keys.remove();
            if (!key.isValid()) {
                continue;
            }
            Handler handler = (Handler) key.attachment();
            try {
                if (key.isValid() && key.isAcceptable()) {
                    handler.onAccept(key);
                }
                if (key.isValid() && key.isReadable()) {
                    handler.onRead(key);
                }
                if (key.isValid() && key.isWritable()) {
                    handler.onWrite(key);
                }
            } catch (IOException | RuntimeException e) {
                key.cancel();
                try {
                    key.channel().close();
                } catch (IOException ignored) {
                    // already closing
                }
            }
        }
    }

    private long nextTimeoutMillis() {
        TimedTask next = timers.peek();
        if (next == null) {
            return 1_000L;
        }
        long waitNanos = next.dueNanos - System.nanoTime();
        if (waitNanos <= 0L) {
            return 0L;
        }
        long millis = TimeUnit.NANOSECONDS.toMillis(waitNanos);
        return Math.max(millis, 1L);
    }

    private void closeChannels() {
        if (!selector.isOpen()) {
            return;
        }
        for (SelectionKey key : selector.keys()) {
            try {
                key.channel().close();
            } catch (IOException ignored) {
                // best-effort shutdown
            }
        }
        try {
            selector.close();
        } catch (IOException ignored) {
            // best-effort shutdown
        }
    }

    private static final class TimedTask implements Comparable<TimedTask> {
        private final long dueNanos;
        private final Runnable task;

        private TimedTask(long dueNanos, Runnable task) {
            this.dueNanos = dueNanos;
            this.task = task;
        }

        @Override
        public int compareTo(TimedTask other) {
            return Long.compare(dueNanos, other.dueNanos);
        }
    }
}
