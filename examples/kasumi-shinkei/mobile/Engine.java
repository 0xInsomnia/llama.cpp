package it.kasumi.shinkei;

/** A single worker owns inference. Only the stop signal crosses threads. File descriptor needed only during open. */
final class Engine implements AutoCloseable {
    static { System.loadLibrary("shinkei"); }
    interface Listener {
        boolean onStep(int token, int position);
    }
    private static native long create(int fd, int threads, boolean vulkan);
    private static native void tune(long ptr, int threads,boolean fast);
    private static native void interrupt(long ptr);
    private static native String placement(long ptr);
    private static native String backend(long ptr);
    private static native long[] counters(long ptr);
    private static native void destroy(long ptr);
    private static native int decode(long ptr, int[] prompt, int limit, boolean reuse, Listener listener);

    private int threads;
    private boolean gpu,fast;
    private long handle;

    boolean ready(int count) { return handle!=0 && threads==count; }

    boolean ready(int count,boolean vk) { return ready(count) && gpu==vk; }

    void open(int fd, int count) { open(fd,count,false); }

    void open(int fd,int count,boolean vk) {
        close();
        long next=create(fd,count,vk);
        synchronized(this) { handle=next; }
        gpu=vk;
        threads=count;
    }

    void preferFast(boolean value) { fast=value; }
    void useThreads(int count) { tune(handle,count,fast); }
    String placement() { return placement(handle); }
    synchronized void stop() { if (handle!=0) interrupt(handle); }
    String backend() { return backend(handle); }
    long[] counters() { return counters(handle); }

    // Warm both graphs and the output projection without retaining a
    // generated answer. Each measured run explicitly disables prefix reuse.
    void warmUp(int[] prompt,Listener listener) {
        run(java.util.Arrays.copyOf(prompt,Math.min(5,prompt.length)),1,false,listener);
    }

    int run(int[] prompt, int limit, boolean reuse, Listener listener) {
        if (handle==0) throw new IllegalStateException("Motore non disponibile");
        return decode(handle,prompt,limit,reuse,listener);
    }

    @Override public void close() {
        long old;
        synchronized(this) { old=handle; handle=0; }
        if (old!=0) destroy(old);
    }
}
