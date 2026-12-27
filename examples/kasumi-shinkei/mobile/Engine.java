package it.kasumi.shinkei;

/** Confined to a single worker. File descriptor needed only during open. */
final class Engine implements AutoCloseable {
    static { System.loadLibrary("shinkei"); }
    interface Listener {
        boolean onStep(int token, int position);
    }
    private static native long create(int fd, int threads);
    private static native void destroy(long ptr);
    private static native int decode(long ptr, int[] prompt, int limit, boolean reuse, Listener listener);

    private int threads;
    private long handle;

    boolean ready(int count) { return handle!=0 && threads==count; }

    void open(int fd, int count) {
        close();
        handle=create(fd,count);
        threads=count;
    }

    int run(int[] prompt, int limit, boolean reuse, Listener listener) {
        if (handle==0) throw new IllegalStateException("Motore non disponibile");
        return decode(handle,prompt,limit,reuse,listener);
    }

    @Override public void close() {
        if (handle!=0) {
            destroy(handle);
            handle=0;
        }
    }
}
