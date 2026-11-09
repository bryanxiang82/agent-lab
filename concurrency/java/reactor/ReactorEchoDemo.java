package reactor;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.ByteBuffer;
import java.nio.channels.SelectionKey;
import java.nio.channels.ServerSocketChannel;
import java.nio.channels.SocketChannel;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Interview-sized case: one reactor thread accepts TCP connections and echoes bytes.
 *
 * <p>The client is an ordinary blocking socket. Only the server runs on the event loop.
 */
public final class ReactorEchoDemo {
    public static void main(String[] args) throws Exception {
        EventLoop loop = new EventLoop();
        loop.start();

        AtomicInteger port = new AtomicInteger();
        CountDownLatch bound = new CountDownLatch(1);
        loop.submit(() -> {
            try {
                port.set(listen(loop));
                bound.countDown();
            } catch (IOException e) {
                e.printStackTrace(System.err);
            }
        });
        if (!bound.await(2, TimeUnit.SECONDS)) {
            loop.close();
            throw new IllegalStateException("server did not bind");
        }

        byte[] message = "hello".getBytes(StandardCharsets.UTF_8);
        byte[] echoed = echo(port.get(), message);
        loop.close();
        loop.join();

        String text = new String(echoed, StandardCharsets.UTF_8);
        if (!"hello".equals(text)) {
            throw new IllegalStateException("expected hello, got " + text);
        }
        System.out.println("echo ok: " + text);
    }

    /** Called on the reactor thread. Returns the bound local port. */
    private static int listen(EventLoop loop) throws IOException {
        ServerSocketChannel server = ServerSocketChannel.open();
        server.bind(new InetSocketAddress("127.0.0.1", 0));
        loop.register(server, SelectionKey.OP_ACCEPT, new AcceptHandler());
        return server.socket().getLocalPort();
    }

    private static byte[] echo(int port, byte[] message) throws IOException {
        try (Socket socket = new Socket()) {
            socket.connect(new InetSocketAddress("127.0.0.1", port), 2_000);
            socket.setSoTimeout(2_000);
            OutputStream out = socket.getOutputStream();
            out.write(message);
            out.flush();
            byte[] got = new byte[message.length];
            InputStream in = socket.getInputStream();
            int off = 0;
            while (off < got.length) {
                int n = in.read(got, off, got.length - off);
                if (n < 0) {
                    break;
                }
                off += n;
            }
            if (off != got.length) {
                throw new IOException("short echo: " + off);
            }
            return got;
        }
    }

    /** One accepted connection. Reads into a buffer, then writes those bytes back. */
    private static final class EchoHandler implements Handler {
        private final ByteBuffer buffer = ByteBuffer.allocate(1024);

        @Override
        public void onRead(SelectionKey key) throws IOException {
            SocketChannel channel = (SocketChannel) key.channel();
            buffer.clear();
            int n = channel.read(buffer);
            if (n < 0) {
                key.cancel();
                channel.close();
                return;
            }
            if (n == 0) {
                return;
            }
            buffer.flip();
            key.interestOps(SelectionKey.OP_WRITE);
        }

        @Override
        public void onWrite(SelectionKey key) throws IOException {
            SocketChannel channel = (SocketChannel) key.channel();
            channel.write(buffer);
            if (!buffer.hasRemaining()) {
                key.interestOps(SelectionKey.OP_READ);
            }
        }
    }

    private static final class AcceptHandler implements Handler {
        @Override
        public void onAccept(SelectionKey key) throws IOException {
            ServerSocketChannel server = (ServerSocketChannel) key.channel();
            SocketChannel channel = server.accept();
            if (channel == null) {
                return;
            }
            channel.configureBlocking(false);
            channel.register(key.selector(), SelectionKey.OP_READ, new EchoHandler());
        }
    }
}
