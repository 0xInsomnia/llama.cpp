package it.kasumi.shinkei;

import java.io.FileInputStream;

/** Synthetic boundary tests and optional JNI cancellation test using an injected RAM signal. */
public final class CheckPressure {
    private static void require(boolean value) { if (!value) throw new AssertionError(); }
    private static void paused(Runnable action) {
        try { action.run(); throw new AssertionError("stop missing"); }
        catch (PressureGuard.Pause expected) { System.out.println(expected.getMessage()); }
    }
    public static void main(String[] args) throws Exception {
        int[] ram={2048},heat={0};
        PressureGuard g=new PressureGuard(()->ram[0],()->heat[0]);
        g.beforeOpen();
        g.begin(0);
        require(g.observe(-1,5000000000L,90000));
        require(g.observe(1,10000000000L,90000));
        require(g.observe(1,10600000000L,80000));
        require(!g.observe(1,13600000000L,16384));
        paused(g::finish);
        g.begin(0);
        require(g.observe(1,1,-1));
        require(g.observe(1,1400000001L,10000));
        require(g.observe(1,1600000001L,100));
        require(g.observe(1,2800000001L,8192));
        require(!g.observe(1,4000000001L,8192));
        paused(g::finish);
        // 0.29 stopped at T3. The first slow interval here is the
        // smallest that qualifies. Only the T3 duration/count were logged.
        g.begin(0);
        require(g.observe(1,1,-1));
        require(g.observe(1,1200000001L,8192));
        require(!g.observe(1,3469000001L,48691));
        try { g.finish(); throw new AssertionError("T3 missing"); }
        catch (PressureGuard.Pause p) {
            require(p.getMessage().equals("Pausa a T3 · 2269 ms · 48691 fault maggiori"));
        }
        g.begin(0);
        require(g.observe(1,1,-1));
        require(g.observe(1,2269000001L,48691));
        g.finish();
        g.begin(0);
        for (int i=1;i<=16;i++) require(g.observe(1,i*4200000000L,-1));
        ram[0]=767;
        paused(g::beforeOpen);
        g.begin(0);
        ram[0]=383;
        require(!g.observe(-1,750000000L,-1));
        paused(g::finish);
        ram[0]=2048;
        heat[0]=2;
        paused(g::beforeOpen);
        heat[0]=0;
        g.begin(0);
        g.finish();
        System.out.println("PASS synthetic limits and reset");
        if (args.length==0) return;
        Bpe bpe=new Bpe(new FileInputStream(args[0]));
        int[] prompt=bpe.prompt("quanto fa 4+4",true);
        try (Engine e=new Engine()) {
            e.protect(g);
            for (boolean compact:new boolean[]{false,true}) {
                e.open(0,5,false,512,false,compact);
                e.useThreads(5);
                boolean[] slow={false};
                paused(()->e.run(prompt,16,true,(id,step)->{
                    if (!slow[0]) {
                        slow[0]=true;
                        ram[0]=0;
                        try { Thread.sleep(800); } catch (InterruptedException ex) { throw new AssertionError(); }
                    }
                    return true;
                }));
                ram[0]=2048;
                require(e.run(prompt,2,true,(id,step)->true)==0);
                e.close();
            }
        }
        System.out.println("PASS injected JNI pause and clean prefix on both modes");
    }
}
