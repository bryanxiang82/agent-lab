package reactor;

import java.io.IOException;
import java.nio.channels.SelectionKey;

/**
 * Callback for one ready channel. Invoked only on the event-loop thread.
 */
public interface Handler {
    default void onAccept(SelectionKey key) throws IOException {}

    default void onRead(SelectionKey key) throws IOException {}

    default void onWrite(SelectionKey key) throws IOException {}
}
