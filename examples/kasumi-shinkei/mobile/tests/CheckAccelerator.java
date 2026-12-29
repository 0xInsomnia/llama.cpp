package it.kasumi.shinkei;
import it.kasumi.shinkei.LayerTest.Battery;
import java.io.FileInputStream;

public final class CheckAccelerator {
    static void expect(boolean v) { if (!v) throw new AssertionError(); }
    public static void main(String[] args) throws Exception {
        for (int k=0;k<5;k++) {
            AcceleratorTest.Meter m=new AcceleratorTest.Meter();
            for (int i=0;i<=8;i++) {
                Battery b=new Battery(-1,-1,4000,k==1 ? 500000 : k==2 ? Long.MIN_VALUE : -500000);
                m.add(i*(k==3 ? 4000000000L : 1000000000L),i==3 && k==4 ? null : b,i==4);
            }
            expect(m.report().startsWith(k==0 ? "circa 500 mJ/token" : "n.d."));
        }
        // Recreate a suspicious ~5 mJ/token over 19.55 seconds. Do
        // not infer a 1000x multiplier from a small reported current.
        for (long raw:new long[]{-2050,-2050000,-20000000}) {
            AcceleratorTest.Meter m=new AcceleratorTest.Meter();
            for (int i=0;i<35;i++)
                m.add(575000000L*i,new Battery(-1,-1,4000,raw),i==17);
            expect(m.diagnostics().contains(Long.toString(raw)));
            if (raw==-2050000) expect(m.report().startsWith("circa 5010 mJ/token"));
            else expect(m.report().startsWith("n.d. · potenza fuori intervallo"));
        }
        if (args.length>1 && args[1].equals("both")) {
            AcceleratorTest.Meter live=new AcceleratorTest.Meter();
            java.util.concurrent.CountDownLatch ticks=new java.util.concurrent.CountDownLatch(6);
            java.util.function.Supplier<Battery> supply=()->{
                ticks.countDown();
                return new Battery(-1,-1,4000,-500000);
            };
            try (AcceleratorTest.Meter active=live) {
                active.start(supply);
                expect(ticks.await(6,java.util.concurrent.TimeUnit.SECONDS));
                active.sample(supply,true);
            }
            int points=live.points;
            live.sample(supply,false);
            expect(points==live.points && live.report().contains("corrente e tensione"));
        }
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        try (Engine e=new Engine()) {
            try { e.accelerator(0,128,256,1); throw new AssertionError(); }
            catch (IllegalStateException expected) {}
            try { e.fullMatrix(2); throw new AssertionError(); }
            catch (IllegalStateException expected) {}
            try { AcceleratorTest.run(e,0,tokenizer,()->true,x->{},()->null,AcceleratorTest.SHORT,x->{}); throw new AssertionError(); }
            catch (IllegalStateException expected) {}
            expect(!e.ready(5));
            String scenario=args.length>1 ? args[1] : "";
            boolean gradual=java.util.Arrays.asList("mock","both","drop","fail").contains(scenario);
            int mode=gradual ? AcceleratorTest.GRADUAL :
                     scenario.equals("cpu") ? AcceleratorTest.CPU : AcceleratorTest.SHORT;
            StringBuilder partial=new StringBuilder();
            LayerTest.Result r=AcceleratorTest.run(e,0,tokenizer,()->false,phase->{
                System.err.println(phase);
                if (phase.startsWith("enn ·") || phase.startsWith("Matrice completa")) expect(!e.ready(5));
                if (phase.startsWith("enn ·")) expect(partial.indexOf("Livello 36")>=0);
                if (phase.equals("Matrice completa · livello 3")) {
                    int[][] invalid={{0,2560,9728,1},{0,512,4096,2},{1,0,256,4},
                            {2,256,512,1},{2,128,256,4},{4,128,256,1}};
                    for (int[] shape:invalid) {
                        try {
                            e.accelerator(shape[0],shape[1],shape[2],shape[3]);
                            throw new AssertionError("Unsafe shape accepted");
                        } catch (IllegalStateException expected) {
                            expect(expected.getMessage().contains("non ammessi"));
                        }
                    }
                }
            },()->null,mode,text->{
                expect(text.startsWith(partial.toString()));
                partial.setLength(0);
                partial.append(text);
            });
            System.out.println(r.full);
            expect(partial.toString().equals(r.full));
            boolean mock=gradual || scenario.equals("short");
            expect(!r.full.contains("enn · 2.560 × 9.728"));
            if (mock) {
                int expected=1;
                if (gradual) {
                    expect(!r.full.contains("Conv 1×1"));
                    if (scenario.equals("fail")) {
                        expected=2;
                        expect(r.summary.contains("sospese") && !r.full.contains("enn · 512 × 1.024"));
                    } else {
                        expected=scenario.equals("both") ? 20 : 10;
                        expect(r.full.contains("enn · 512 × 4.096"));
                        String counts=scenario.equals("both") ? "20/20" : scenario.equals("drop") ? "10/12" : "10/11";
                        expect(r.summary.contains(counts+" prove validate"));
                        if (scenario.equals("drop")) {
                            expect(r.full.contains("SCARTATO") && r.full.contains("NO ·"));
                            expect(r.summary.contains("INT8 · 512 × 4.096 / 128 × 256"));
                            expect(r.summary.contains("UINT8 · 256 × 512 / 256 × 512"));
                        }
                    }
                } else {
                    expect(r.full.contains("FC UINT8 · NO") && r.full.contains("Conv 1×1 INT8 · ERRORE"));
                    expect(r.full.contains("Conv 1×1 UINT8 · SCARTATO") && r.full.contains("HW n.d."));
                    expect(r.summary.contains("campione piccolo · 1/4"));
                }
                expect(r.full.split("OK · ",-1).length==expected+1);
                expect(r.full.split("CPU 1 thread, stessi dati",-1).length==expected+1);
                expect(r.full.split("tempo enn/CPU ",-1).length==expected+1);
            } else if (mode==AcceleratorTest.CPU) {
                expect(!r.full.contains("NNAPI") && r.full.contains("driver enn escluso"));
            } else expect(r.full.contains("N/D"));
            expect(r.full.split("Attivi rispetto a tutti",-1).length==4);
            expect(r.full.split("Attivi rispetto a INT8 denso",-1).length==4);
            expect(r.full.contains("Livello 36") && !e.ready(5));
            expect(r.full.split("389.120/389.120",-1).length==4);
            System.out.println("PASS: stop, energy, full FFN, grouped sums, isolation, "+
                    (mock ? "mock "+scenario : mode==AcceleratorTest.CPU ? "no NNAPI" : "missing driver"));
        }
    }
}
