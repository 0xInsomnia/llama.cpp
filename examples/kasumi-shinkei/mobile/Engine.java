package it.kasumi.shinkei;

/** Confined to a single worker. File descriptor needed only during open. */
final class Engine implements AutoCloseable {
    static { System.loadLibrary("shinkei"); }
    interface Listener {
        boolean onStep(int token, int position);
    }
    private static native long create(int fd, int threads, boolean vulkan);
    private static native void tune(long ptr, int threads);
    private static native String backend(long ptr);
    private static native long[] counters(long ptr);
    private static native void destroy(long ptr);
    private static native int decode(long ptr, int[] prompt, int limit, boolean reuse, Listener listener);

    private int threads;
    private boolean gpu;
    private long handle;

    boolean ready(int count) { return handle!=0 && threads==count; }

    boolean ready(int count,boolean vk) { return ready(count) && gpu==vk; }

    void open(int fd, int count) { open(fd,count,false); }

    void open(int fd,int count,boolean vk) {
        close();
        handle=create(fd,count,vk);
        gpu=vk;
        threads=count;
    }

    void useThreads(int count) { tune(handle,count); }
    String backend() { return backend(handle); }
    long[] counters() { return counters(handle); }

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
