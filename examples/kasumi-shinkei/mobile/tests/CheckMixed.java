package it.kasumi.shinkei;

import java.io.FileInputStream;

public final class CheckMixed {
    static void expect(boolean ok) { if (!ok) throw new AssertionError(); }
    public static void main(String[] args) throws Exception {
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        int[] prompt=tokenizer.prompt("quanto fa 4+4",false);
        int[] original=new int[32];
        try (Engine engine=new Engine()) {
            engine.open(0,5,false,512);
            engine.useThreads(5);
            engine.warmUp(prompt,(id,step)->true);
            StringBuilder report=new StringBuilder();
            expect(!Comparison.allow(1,1791,5,false) && Comparison.allow(1,1792,5,false));
            expect(!Comparison.allow(2,3000,5,false) && !Comparison.allow(0,3000,5,true));
            expect(!Comparison.allow(0,2048,0,false));
            String aggregate=Comparison.result(new long[]{14000000000L,10000000000L,12000000000L,16000000000L},
                    new long[]{10000000000L,8000000000L,8000000000L,10000000000L},
                    1,new int[]{32,31,32,32});
            expect(aggregate.contains("+25,0%") && aggregate.contains("cambiato"));
            expect(aggregate.contains("A · 3,10 tok/s · media 15,00 s"));
            expect(aggregate.contains("B · 3,88 tok/s · media 11,00 s"));
            boolean ok=Comparison.run(engine,prompt,5,original,()->0,()->2800,()->0,()->false,
                    value->{},value->{},report);
            System.out.println(report);
            expect(ok && report.toString().contains("A2 32/32"));
            try {
                long bytes=engine.packMixed();
                expect(bytes>470L*1048576 && bytes<480L*1048576);
                try { engine.compare(prompt,true,new int[31],(id,step)->true); throw new AssertionError(); }
                catch (IllegalStateException expected) {}
                engine.compare(prompt,true,original,(id,step)->id<0);
                expect(engine.fastCounters()[3]==1);
            } finally { engine.releaseMixed(); }
            int[] n={0};
            final int[] expectedIds=original;
            engine.trial(prompt,false,(id,step)->{
                if (id>=0) expect(id==expectedIds[n[0]++]);
                return true;
            });
            expect(n[0]==32);
            System.out.println("PASS: A-B-B-A, baseline replay, invalid input, abort and restore");
        }
    }
}
