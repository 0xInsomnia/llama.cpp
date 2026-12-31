package it.kasumi.shinkei;

import java.io.FileInputStream;
import java.util.concurrent.atomic.AtomicBoolean;

public final class CheckPaired {
    private static void expect(boolean v) { if (!v) throw new AssertionError(); }
    private static void reject(Runnable op) {
        try { op.run(); throw new AssertionError("Invalid trial accepted"); }
        catch (IllegalStateException expected) {}
    }
    private static void stats() {
        long[] rows=new long[16*4*7];
        for (int k=0;k<64;k++) {
            int j=k*7;
            rows[j]=rows[j+2]=1000000;
            rows[j+1]=rows[j+3]=800000;
            rows[j+5]=608;
            rows[j+6]=(k/4+k%4)%2;
        }
        reject(()->new PairedTest.Layer(new long[0]));
        PairedTest.Layer m=new PairedTest.Layer(rows);
        expect(m.wins==16 && m.skipped==25 && m.noFault==64 && m.unknown==0);
        expect(m.report(3).contains("-20,00%"));
        String summary=PairedTest.summary(new PairedTest.Layer[]{m,m,m});
        expect(summary.contains("C Attivi 2,400 ms") && summary.contains("36 · -20,00%"));
        rows[4]=2500; rows[11]=-1;
        rows[1]=1000000000;
        m=new PairedTest.Layer(rows);
        expect(m.noFault==62 && m.unknown==1 && m.wins==16 && m.delta[0]<0);
        rows[6]=1;
        reject(()->new PairedTest.Layer(rows));
        for (int k=0;k<64;k++) {
            int j=k*7;
            rows[j+6]=(k/4+k%4)%2;
            rows[j+4]=-1;
            // Pure order effect. Both methods take longer when first.
            rows[j]=rows[j+3]=(rows[j+6]==0 ? 2 : 1)*1000000;
            rows[j+1]=rows[j+2]=(rows[j+6]==0 ? 1 : 2)*1000000;
        }
        m=new PairedTest.Layer(rows);
        expect(m.noFault==0 && m.unknown==64 && m.wins==0);
        expect(m.report(3).contains("segno opposto") && m.report(3).contains("C / B n.d."));
        expect(PairedTest.summary(new PairedTest.Layer[]{m,m,m}).contains("+0,00%"));
        System.out.println("PASS: balanced orders, wins, missing counters, fault filter and outlier");
    }
    public static void main(String[] args) throws Exception {
        stats();
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        int[] prompt=tokenizer.prompt("quanto fa 4+4",false);
        try (Engine e=new Engine()) {
            reject(()->e.pairLayer(2));
            reject(()->PairedTest.run(e,0,tokenizer,()->false,x->{},()->null,()->0,()->767,x->{}));
            expect(!e.ready(5));
            e.open(0,5,false,512,false);
            reject(()->e.capturePairs(prompt,(t,s)->true));
            e.close();
            e.open(0,5,false,512,true);
            e.capturePairs(prompt,(t,s)->t<0);
            reject(e::detachReplay);
            e.close();
            AtomicBoolean abort=new AtomicBoolean();
            reject(()->PairedTest.run(e,0,tokenizer,abort::get,
                    x->{if (x.endsWith("livello 3")) { abort.set(true); e.stop(); }},
                    ()->null,()->0,()->2800,x->{}));
            expect(abort.get() && !e.ready(5));
            String[] last={""};
            LayerTest.Result result=PairedTest.run(e,0,tokenizer,()->false,
                    x->{if (x.startsWith("Confronto B/C")) expect(!e.ready(5));},
                    ()->null,()->0,()->2800,x->last[0]=x);
            System.out.println(result.full);
            expect(!e.ready(5) && last[0].contains("Livello 36") && result.full.startsWith(last[0]));
            expect(result.full.contains("Livello 04") && !result.full.contains("Livello 18"));
            expect(result.full.split("128/128 coppie",-1).length==4);
            expect(result.full.contains("Energia telefono · n.d.") && result.summary.contains("384/384"));
            reject(()->e.pairLayer(2));
            System.out.println("PASS: guard, abort, release, detached FFN parity and cleanup");
        }
    }
}
