package reactor.mininetty;

import reactor.EventLoop;
import reactor.Handler;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.ByteBuffer;
import java.nio.channels.ClosedSelectorException;
import java.nio.channels.SelectionKey;
import java.nio.channels.ServerSocketChannel;
import java.nio.channels.SocketChannel;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Master/slave server in Netty's shape.
 *
 * <p>The boss event loop only accepts. Each accepted socket is handed round-robin to a worker
 * event loop, and that worker is the only thread that reads or writes it. Every worker has a
 * private pool for slow business. The pool never touches a channel; it submits the reply back
 * onto its worker loop.
 */
public final class MiniNetty {
    private final EventLoop boss;
    private final Worker[] workers;
    private int cursor;

    public MiniNetty(int workerCount, int businessThreadsPerWorker) throws IOException {
        if (workerCount < 1 || businessThreadsPerWorker < 1) {
            throw new IllegalArgumentException("need at least one worker and one business thread");
        }
        this.boss = new EventLoop("boss");
        this.workers = new Worker[workerCount];
        for (int i = 0; i < workerCount; i++) {
            workers[i] = new Worker(i, businessThreadsPerWorker);
        }
    }

    public void start() {
        for (Worker worker : workers) {
            worker.loop.start();
        }
        boss.start();
    }

    /** Binds {@code 127.0.0.1} on an ephemeral port and returns that port. */
    public int bind() throws InterruptedException {
        AtomicInteger port = new AtomicInteger(-1);
        CountDownLatch bound = new CountDownLatch(1);
        boss.submit(() -> {
            try {
                ServerSocketChannel server = ServerSocketChannel.open();
                server.bind(new InetSocketAddress("127.0.0.1", 0));
                boss.register(server, SelectionKey.OP_ACCEPT, new AcceptHandler());
                port.set(server.socket().getLocalPort());
            } catch (IOException e) {
                e.printStackTrace(System.err);
            } finally {
                bound.countDown();
            }
        });
        if (!bound.await(2, TimeUnit.SECONDS) || port.get() < 0) {
            throw new IllegalStateException("server did not bind");
        }
        return port.get();
    }

    public void close() throws InterruptedException {
        boss.close();
        for (Worker worker : workers) {
            worker.loop.close();
        }
        boss.join();
        for (Worker worker : workers) {
            worker.loop.join();
            worker.business.shutdown();
        }
        for (Worker worker : workers) {
            if (!worker.business.awaitTermination(1, TimeUnit.SECONDS)) {
                worker.business.shutdownNow();
            }
        }
    }

    /** Called only on the boss thread. */
    private Worker nextWorker() {
        Worker worker = workers[cursor];
        cursor = (cursor + 1) % workers.length;
        return worker;
    }

    private final class AcceptHandler implements Handler {
        @Override
        public void onAccept(SelectionKey key) throws IOException {
            ServerSocketChannel server = (ServerSocketChannel) key.channel();
            SocketChannel channel = server.accept();
            if (channel == null) {
                return;
            }
            Worker worker = nextWorker();
            // Register on the worker's selector, not the boss selector.
            worker.loop.submit(() -> Connection.open(worker, channel));
        }
    }

    /**
     * One connection, owned by a single worker loop. Read and write run here.
     * {@link #work} runs on that worker's pool.
     */
    private static final class Connection implements Handler {
        private final Worker worker;
        private final ByteBuffer readBuf = ByteBuffer.allocate(1024);
        private ByteBuffer writeBuf;

        private Connection(Worker worker) {
            this.worker = worker;
        }

        private static void open(Worker worker, SocketChannel channel) {
            try {
                worker.loop.register(channel, SelectionKey.OP_READ, new Connection(worker));
            } catch (IOException e) {
                try {
                    channel.close();
                } catch (IOException ignored) {
                    // already closing
                }
            }
        }

        @Override
        public void onRead(SelectionKey key) throws IOException {
            SocketChannel channel = (SocketChannel) key.channel();
            readBuf.clear();
            int n = channel.read(readBuf);
            if (n < 0) {
                close(key);
                return;
            }
            if (n == 0) {
                return;
            }
            byte[] in = new byte[n];
            readBuf.flip();
            readBuf.get(in);
            // Drop interest until the reply is queued, so this loop will not read again yet.
            key.interestOps(0);
            worker.business.execute(() -> onBusiness(key, in));
        }

        @Override
        public void onWrite(SelectionKey key) throws IOException {
            SocketChannel channel = (SocketChannel) key.channel();
            channel.write(writeBuf);
            if (!writeBuf.hasRemaining()) {
                writeBuf = null;
                key.interestOps(SelectionKey.OP_READ);
            }
        }

        /** Runs on the worker's business pool, never on the event loop. */
        private void onBusiness(SelectionKey key, byte[] in) {
            try {
                byte[] out = work(in);
                handBack(() -> beginWrite(key, out));
            } catch (RuntimeException e) {
                e.printStackTrace(System.err);
                handBack(() -> close(key));
            }
        }

        private void beginWrite(SelectionKey key, byte[] out) {
            if (!key.isValid()) {
                return;
            }
            writeBuf = ByteBuffer.wrap(out);
            key.interestOps(SelectionKey.OP_WRITE);
        }

        private void handBack(Runnable task) {
            try {
                worker.loop.submit(task);
            } catch (ClosedSelectorException ignored) {
                // loop already shut down
            }
        }

        private static void close(SelectionKey key) {
            key.cancel();
            try {
                key.channel().close();
            } catch (IOException ignored) {
                // already closing
            }
        }
    }

    /** Stands in for application work that must not block an event loop. */
    private static byte[] work(byte[] in) {
        try {
            Thread.sleep(50);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        String text = new String(in, StandardCharsets.UTF_8);
        System.out.println("business " + Thread.currentThread().getName() + " handled " + text);
        return text.toUpperCase(Locale.ROOT).getBytes(StandardCharsets.UTF_8);
    }

    private static final class Worker {
        final EventLoop loop;
        final ExecutorService business;

        Worker(int index, int businessThreads) throws IOException {
            this.loop = new EventLoop("worker-" + index);
            AtomicInteger names = new AtomicInteger();
            ThreadFactory factory = task ->
                    new Thread(task, "worker-" + index + "-biz-" + names.getAndIncrement());
            this.business = Executors.newFixedThreadPool(businessThreads, factory);
        }
    }
}
