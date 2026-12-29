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
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        try (Engine e=new Engine()) {
            try { e.accelerator(0,true); throw new AssertionError(); }
            catch (IllegalStateException expected) {}
            try { e.fullMatrix(2); throw new AssertionError(); }
            catch (IllegalStateException expected) {}
            try { AcceleratorTest.run(e,0,tokenizer,()->true,x->{},()->null,AcceleratorTest.SHORT,x->{}); throw new AssertionError(); }
            catch (IllegalStateException expected) {}
            expect(!e.ready(5));
            String scenario=args.length>1 ? args[1] : "";
            int mode=scenario.equals("mock") ? AcceleratorTest.EXTENDED :
                     scenario.equals("cpu") ? AcceleratorTest.CPU : AcceleratorTest.SHORT;
            StringBuilder partial=new StringBuilder();
            LayerTest.Result r=AcceleratorTest.run(e,0,tokenizer,()->false,phase->{
                System.err.println(phase);
                if (phase.startsWith("enn ·") || phase.startsWith("Matrice completa")) expect(!e.ready(5));
                if (phase.startsWith("enn ·")) expect(partial.indexOf("Livello 36")>=0);
            },()->null,mode,text->{
                expect(text.startsWith(partial.toString()));
                partial.setLength(0);
                partial.append(text);
            });
            System.out.println(r.full);
            expect(partial.toString().equals(r.full));
            boolean mock=scenario.equals("mock") || scenario.equals("short");
            if (mock) {
                expect(r.full.contains("FC UINT8 · NO") && r.full.contains("Conv 1×1 INT8 · ERRORE"));
                expect(r.full.contains("Conv 1×1 UINT8 · SCARTATO") && r.full.contains("HW n.d."));
                expect(r.summary.contains("campione piccolo · 1/4"));
                int expected=mode==AcceleratorTest.EXTENDED ? 2 : 1;
                expect(r.full.split("OK · ",-1).length==expected+1);
                expect(r.full.split("CPU 1 thread, stessi dati",-1).length==expected+1);
                expect(r.full.contains("enn · 2.560 × 9.728")==(expected==2));
            } else if (mode==AcceleratorTest.CPU) {
                expect(!r.full.contains("NNAPI") && r.full.contains("driver enn escluso"));
            } else expect(r.full.contains("N/D"));
            expect(r.full.contains("Livello 36") && !e.ready(5));
            expect(r.full.split("389.120/389.120",-1).length==4);
            System.out.println("PASS: stop, energy, full FFN, grouped sums, isolation, "+
                    (mock ? "mock driver selection and rejection" : "missing driver"));
        }
    }
}
