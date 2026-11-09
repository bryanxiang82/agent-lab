package reactor.mininetty;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.charset.StandardCharsets;

/**
 * Two blocking clients. Each connection is accepted by the boss and served by the next worker.
 * The worker reads the bytes, a pool thread uppercases them, and the same worker writes them back.
 */
public final class MiniNettyDemo {
    public static void main(String[] args) throws Exception {
        MiniNetty netty = new MiniNetty(2, 2);
        netty.start();
        try {
            int port = netty.bind();
            check(port, "hello", "HELLO");
            check(port, "netty", "NETTY");
        } finally {
            netty.close();
        }
    }

    private static void check(int port, String message, String expected) throws IOException {
        byte[] echoed = exchange(port, message.getBytes(StandardCharsets.UTF_8));
        String text = new String(echoed, StandardCharsets.UTF_8);
        if (!expected.equals(text)) {
            throw new IllegalStateException("expected " + expected + ", got " + text);
        }
        System.out.println("echo ok: " + text);
    }

    private static byte[] exchange(int port, byte[] message) throws IOException {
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
                throw new IOException("short reply: " + off);
            }
            return got;
        }
    }
}
