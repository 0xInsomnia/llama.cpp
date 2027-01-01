package it.kasumi.shinkei;

import java.io.FileInputStream;

/** Host JNI and report checks. Run with the vocabulary and the pinned model on stdin. */
public final class CheckWindow {
    private static void require(boolean ok) {
        if (!ok) throw new AssertionError();
    }
    private static StorageTest.Pass pass(int ms) {
        StorageTest.Pass p=new StorageTest.Pass();
        long[] counters=new long[16];
        for (int i=0;i<16;i++) p.add(i,1000000L*(i+1)*ms,counters);
        p.end=p.last;
        return p;
    }
    private static void reports() {
        StorageTest.Pass[] p={pass(400),pass(300),pass(310),pass(410)};
        require(StorageTest.windowSummary(p).contains("0.24 più rapida"));
        require(StorageTest.windowSummary(new StorageTest.Pass[]{p[1],p[0],p[3],p[2]}).contains("0.23 più rapida"));
        p[1].faults=2;
        require(StorageTest.windowSummary(p).contains("cautela"));
        p[1].thermalEnd=2;
        require(StorageTest.windowSummary(p).contains("termico"));
        p[1]=pass(395);
        require(StorageTest.windowSummary(p).contains("Nessun vantaggio"));
        p[1].ids[5]++;
        require(StorageTest.windowSummary(p).contains("diverse"));
    }
    public static void main(String[] args) throws Exception {
        reports();
        if (args.length==0) return;
        try (Engine e=new Engine()) {
            Bpe bpe=new Bpe(new FileInputStream(args[0]));
            boolean cancelled=false;
            try {
                StorageTest.windows(e,0,bpe,()->true,s->{},()->0,()->2048,s->{});
            } catch (IllegalStateException expected) { cancelled=true; }
            require(cancelled && !e.ready(5));
            int[] saves={0};
            e.protect(new PressureGuard(()->2048,()->0));
            LayerTest.Result result=StorageTest.windows(e,0,bpe,()->false,System.out::println,
                ()->0,()->2048,s->saves[0]++);
            require(!e.ready(5) && saves[0]==4 && result.summary.contains("4 × 16 token identici"));
            require(result.full.contains("A1") && result.full.contains("C2"));
            System.out.println(result.summary);
            System.out.println("PASS paired window test");
        }
    }
}
