package it.kasumi.shinkei;

/** A single worker owns inference. Only the stop signal crosses threads. File descriptor needed only during open. */
final class Engine implements AutoCloseable {
    static final boolean available;
    static {
        boolean loaded=false;
        try { System.loadLibrary("shinkei"); loaded=true; }
        catch (UnsatisfiedLinkError ignored) {}
        available=loaded;
    }
    interface Listener {
        boolean onStep(int token, int position);
    }
    private static native long create(int fd, int threads, boolean vulkan, int capacity, boolean inspect);
    static native long[] sampleAdaptive(int capacity,int start,int order);
    private static native long createReference(int fd,int threads,int capacity);
    private static native long createCompact(int fd,int threads,int capacity);
    private static native long createWide(int fd,int threads,int capacity);
    private static native void enablePulses(long ptr,boolean sparse);
    private static native void q4File(long ptr,String path,boolean sparse,Listener progress);
    boolean q4() { return pulseProfile==5 || pulseProfile==6; }
    void buildQ4(java.io.File out,Listener progress) {
        if (!wide || pulseProfile!=0 || progress==null) throw new IllegalStateException("Preparazione Q4");
        q4File(handle,out.getAbsolutePath(),false,progress);
    }
    void attachQ4(java.io.File in,int profile) {
        if (!wide || pulseProfile!=0 || (profile!=5 && profile!=6))
            throw new IllegalStateException("Profilo Q4 non valido");
        q4File(handle,in.getAbsolutePath(),profile==6,null);
        pulseProfile=profile;
    }
    private boolean compact,wide;
    private int pulseProfile;
    int pulseProfile() { return pulseProfile; }
    void openPulse(int fd,int count,int slots,int profile) {
        if (profile!=3 && profile!=4) throw new IllegalArgumentException("Profilo impulsi");
        openWide(fd,count,slots);
        try {
            enablePulses(handle,profile==4);
            pulseProfile=profile;
        } catch (RuntimeException | Error failure) {
            close();
            throw failure;
        }
    }
    boolean wide() { return wide; }
    boolean compact() { return compact; }
    private static native double[] layerProbe(long ptr,int layer);
    static native String devices();
    private static native double[] stripedFFN(long ptr,int layer);
    private static native long[] pairedFFN(long ptr,int layer);
    long[] pairLayer(int layer) { return pairedFFN(replay,layer); }
    int capturePairs(int[] prompt,Listener listener) {
        return guarded(handle,prompt,32,false,true,4,null,listener,0);
    }
    private static native String ennBounded(long ptr,int variant,int rows,int cols,int batch);
    private static native long saveReplay(long ptr);
    private static native void closeReplay(long ptr);
    private static native void stopReplay(long ptr);
    private long replay;
    double[] fullMatrix(int layer) { return stripedFFN(replay,layer); }
    String accelerator(int variant,int rows,int cols,int batch) {
        return ennBounded(replay,variant,rows,cols,batch);
    }

    void detachReplay() {
        long next=saveReplay(handle);
        long old;
        synchronized(this) {
            old=handle;
            handle=0;
            replay=next;
        }
        destroy(old);
    }
    double[] measureLayer(int layer) { return layerProbe(handle,layer); }
    private static native void tune(long ptr, int threads,boolean fast);
    private static native void interrupt(long ptr);
    private static native String placement(long ptr);
    private static native String backend(long ptr);
    private static native long[] metrics(long ptr,boolean detailed);
    private static native int readAhead(long ptr);
    private static native double[] experiment(long ptr,boolean full);
    private static native long mixedWeights(long ptr,boolean prepare);
    private static native void cacheFile(long ptr,String path,boolean create,boolean headOnly);
    private static native void destroy(long ptr);
    private static native void setAdapter(long ptr,byte[] verified);
    private static native int decode(long ptr, int[] prompt, int limit, boolean reuse, boolean collect, int profile, int[] baseline, Listener listener,float strength);
    private PressureGuard guard;
    void protect(PressureGuard policy) { guard=policy; }
    private int guarded(long ptr,int[] prompt,int limit,boolean reuse,boolean collect,int profile,
                        int[] baseline,Listener listener,float strength) {
        if (guard==null) return decode(ptr,prompt,limit,reuse,collect,profile,baseline,listener,strength);
        guard.begin(System.nanoTime());
        int skipped=decode(ptr,prompt,limit,reuse,collect,profile,baseline,(id,pos)->
                guard.step(id,System.nanoTime(),this) && listener.onStep(id,pos),strength);
        // Throw only after JNI has cleared the interrupted prefix.
        guard.finish();
        return skipped;
    }
    private static native long[] sampleGates(long ptr,int[] firstBlock,Listener progress);
    long[] gateSample(int[] prompt,Listener progress) {
        if (prompt.length<8 || pulseProfile!=6 || capacity!=128) throw new IllegalStateException("Campione F/G");
        return sampleGates(handle,java.util.Arrays.copyOf(prompt,8),progress);
    }
    void gateReplay(int[] prompt,int[] target,int profile,Listener listener) {
        if (target.length!=16 || (profile!=5 && profile!=6)) throw new IllegalArgumentException("Prova F/G");
        if (pulseProfile!=6 || capacity!=128 || handle==0) throw new IllegalStateException("Motore F/G");
        guarded(handle,prompt,16,false,false,profile,target,listener,0);
    }
    private static native long[] stripeInfo(long ptr,boolean pack);
    long[] stripes(boolean pack) { return stripeInfo(handle,pack); }
    int stripePass(int[] prompt,int mode,int[] baseline,Listener listener) {
        if (mode<0 || mode>2) throw new IllegalArgumentException();
        return guarded(handle,prompt,32,false,false,mode==0 ? 0 : mode+1,baseline,listener,0);
    }

    private int threads,capacity;
    private boolean adapterReady;
    boolean hasLora() { return adapterReady; }
    void installLora(String verifiedBase,Parts.Source asset) throws java.io.IOException {
        if (handle==0 || gpu || cached || pulseProfile!=0) throw new IllegalStateException("LoRA IT richiede CPU e pesi originali");
        if (adapterReady) return;
        byte[] verified=OutputLora.read(verifiedBase,asset);
        setAdapter(handle,verified);
        adapterReady=true;
    }
    void releaseLora() {
        if (handle!=0 && adapterReady) setAdapter(handle,null);
        adapterReady=false;
    }
    int fastChat(int[] prompt,int limit,boolean reuse,int strength,Listener listener) {
        if (strength==0) return run(prompt,limit,reuse,listener);
        if (strength<0 || strength>100) throw new IllegalArgumentException("Intensità LoRA non valida");
        if (!adapterReady || gpu || cached) throw new IllegalStateException("LoRA IT non disponibile");
        return guarded(handle,prompt,limit,reuse,false,0,null,listener,strength/100f);
    }

    // Include all previous turn IDs and the entire requested output budget.
    // The final generated token does not have to be fed into the next step.
    static int slots(int prompt,int limit) {
        if (prompt<1 || prompt>1024 || limit<1 || limit>512) throw new IllegalArgumentException();
        int required=prompt+limit-1;
        return required<=512 ? 512 : required<=1024 ? 1024 : 1536;
    }
    int capacity() { return capacity; }
    boolean fits(int count,boolean vk,int needed) { return ready(count,vk) && capacity>=needed; }
    private boolean gpu,fast,cached,headOnly;
    boolean headOnly() { return cached && headOnly; }
    void setHeadOnly(boolean enabled) {
        if (cached) throw new IllegalStateException("Riapri il motore prima di cambiare i pesi");
        headOnly=enabled;
    }
    boolean cached() { return cached; }
    void buildCache(java.io.File out) { cacheFile(handle,out.getAbsolutePath(),true,false); }
    void attachCache(java.io.File in) {
        cacheFile(handle,in.getAbsolutePath(),false,headOnly);
        cached=true;
    }
    private long handle;

    boolean ready(int count) { return handle!=0 && threads==count; }

    boolean ready(int count,boolean vk) { return ready(count) && gpu==vk; }

    void open(int fd, int count) { open(fd,count,false); }

    void open(int fd,int count,boolean vk) { open(fd,count,vk,1536); }
    void open(int fd,int count,boolean vk,int slots) { open(fd,count,vk,slots,false); }
    void open(int fd,int count,boolean vk,int slots,boolean inspect) {
        open(fd,count,vk,slots,inspect,false);
    }
    void open(int fd,int count,boolean vk,int slots,boolean inspect,boolean small) {
        openInternal(fd,count,vk,slots,inspect,small,false,false);
    }
    void openWide(int fd,int count,int slots) {
        openInternal(fd,count,false,slots,false,false,false,true);
    }
    void openGateTest(int fd) {
        openInternal(fd,5,false,128,false,false,false,true);
    }
    void openWindowTest(int fd,boolean reference) {
        openInternal(fd,5,false,512,false,false,reference,false);
    }
    private void openInternal(int fd,int count,boolean vk,int slots,boolean inspect,boolean small,boolean reference,boolean useWide) {
        if (small && (vk || inspect)) throw new IllegalArgumentException("Stato ridotto solo su CPU");
        if (slots!=512 && slots!=1024 && slots!=1536 && !(useWide && count==5 && slots==128)) throw new IllegalArgumentException();
        close();
        if (guard!=null) guard.beforeOpen();
        long next=useWide ? createWide(fd,count,slots) :
                reference ? createReference(fd,count,slots) : small ? createCompact(fd,count,slots) : create(fd,count,vk,slots,inspect);
        compact=small;
        wide=useWide;
        capacity=slots;
        synchronized(this) { handle=next; }
        gpu=vk;
        threads=count;
    }

    void preferFast(boolean value) { fast=value; }
    void useThreads(int count) { tune(handle,count,fast); }
    String placement() { return placement(handle); }
    synchronized void stop() { if (handle!=0) interrupt(handle); if (replay!=0) stopReplay(replay); }
    String backend() { return backend(handle); }
    long[] counters() { return metrics(handle,true); }
    long[] fastCounters() { return metrics(handle,false); }
    int hint() { return readAhead(handle); }
    double[] spikes() { return spikes(false); }
    double[] spikes(boolean full) { return experiment(handle,full); }
    int trial(int[] prompt,boolean capture,Listener listener) {
        return trial(prompt,32,capture,listener);
    }
    int trial(int[] prompt,int limit,boolean capture,Listener listener) {
        if (limit!=32 && limit!=128) throw new IllegalArgumentException();
        if (handle==0) throw new IllegalStateException("Motore non disponibile");
        return guarded(handle,prompt,limit,false,capture,0,null,listener,0);
    }
    long packMixed() { return mixedWeights(handle,true); }
    void releaseMixed() { if (handle!=0) mixedWeights(handle,false); }
    int compare(int[] prompt,boolean mixed,int[] baseline,Listener listener) {
        return guarded(handle,prompt,32,false,false,mixed ? 1 : 0,baseline,listener,0);
    }

    // Warm both graphs and the output projection without retaining a
    // generated answer. Each measured run explicitly disables prefix reuse.
    void warmUp(int[] prompt,Listener listener) {
        run(java.util.Arrays.copyOf(prompt,Math.min(5,prompt.length)),1,false,listener);
    }

    int run(int[] prompt, int limit, boolean reuse, Listener listener) {
        if (handle==0) throw new IllegalStateException("Motore non disponibile");
        return guarded(handle,prompt,limit,reuse,false,0,null,listener,0);
    }

    @Override public void close() {
        pulseProfile=0;
        wide=compact=cached=headOnly=adapterReady=false;
        long old,saved;
        synchronized(this) { old=handle; handle=0; saved=replay; replay=0; }
        if (old!=0) destroy(old);
        if (saved!=0) closeReplay(saved);
    }
}
