package it.kasumi.shinkei;

import java.io.*;
import java.util.Arrays;

public final class CheckGateTest {
    private static void require(boolean ok) {
        if (!ok) throw new AssertionError();
    }
    private static void filters() {
        GateTest.Pass[] all=new GateTest.Pass[4];
        require(GateTest.summary(all).contains("incerto"));
        for (int i=0;i<4;i++) {
            GateTest.Pass a=all[i]=new GateTest.Pass();
            a.trace.n=16;
            a.trace.first=1000;
            a.trace.last=a.trace.first+3000000000L;
        }
        require(GateTest.summary(all).contains("5,00"));
        all[2].faults=1;
        require(GateTest.summary(all).contains("incerto") && GateTest.summary(all).contains("F → G"));
        all[0].faults=-1;
        require(GateTest.summary(all).contains("nessuna") && !GateTest.summary(all).contains("tok/s"));
        all[2].faults=0;
        require(GateTest.summary(all).contains("G → F"));
        all[0].faults=0;
        all[3].trace.thermalEnd=1;
        require(GateTest.summary(all).contains("incerto"));
        all[3].trace.thermalEnd=0;
        all[3].trace.ids[0]=1;
        require(GateTest.summary(all).contains("incerto"));
        all[3].trace.ids[0]=0;
        all[1].omitted=100;
        require(GateTest.summary(all).contains("incerto"));
        all[1].omitted=0;
        for (GateTest.Pass a:all) a.trace.thermalStart=a.trace.thermalEnd=-1;
        require(GateTest.summary(all).contains("incerto"));
        long[] d={20,10,0,500,45000,20,10,0,500,45000,20,10,0,500,45000,20,10,0,500,45000};
        require(GateTest.sampleReport(d,0,0,false).contains("-50,0%"));
        require(GateTest.sampleReport(d,0,0,false).contains("4,50%"));
        require(GateTest.sampleReport(d,0,1,false).contains("incerti"));
        require(GateTest.sampleReport(d,-1,-1,false).contains("incerti"));
        require(GateTest.sampleReport(d,0,0,true).contains("incerti"));
        // PressureGuard sees T3 before the Java listener. Use a synthetic
        // T2 and split the reported T3 totals across body and head.
        GateTest.Pass[] partial={new GateTest.Pass(),null,null,null};
        long[] m=new long[22];
        partial[0].trace.begin=1;
        partial[0].trace.add(40,1000000000L,m);
        m[9]=1200000000L; m[11]=8192;
        partial[0].trace.add(41,2200000000L,m);
        m[3]=3; m[9]=2000000000L; m[10]=269000000L; m[11]=48000; m[12]=691;
        m[15]=907740;
        String t3=GateTest.diagnostics(partial,m,999,0);
        require(t3.contains("T2 ·") && t3.contains("T3 ·") && t3.contains("48000 / 691") &&
            t3.contains("Q4 residente 886 MiB") && !t3.contains("tok/s"));
        d[2]=1;
        require(GateTest.sampleReport(d,0,0,false).contains("3/4"));
        d[12]=-1;
        require(GateTest.sampleReport(d,0,0,false).contains("incerti"));
        require(!GateTest.sampleReport(d,0,0,false).contains("-50,0%"));
    }
    public static void main(String[] args) throws Exception {
        filters();
        if (args.length==0) return;
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        File dir=new File(args[1]);
        String hash=args[2];
        int[] parts={0},conversions={0},opens={0},runs={0};
        String[] snapshot={""};
        try (Engine e=new Engine()) {
            e.protect(new PressureGuard(()->4096,()->0));
            LayerTest.Result result=GateTest.run(e,0,tokenizer,dir,hash,()->false,
                    s->{
                        if (s.endsWith("%")) conversions[0]++;
                        if (s.startsWith("Apertura")) opens[0]++;
                        if (s.contains("Generazione")) {
                            require(e.capacity()==128 && e.q4());
                            require(s.startsWith("FGGF".substring(runs[0],runs[0]+1)));
                            runs[0]++;
                        }
                    },()->0,()->4096,s->{parts[0]++;});
            System.out.println(result.full);
            require(opens[0]==1 && runs[0]==4 && parts[0]==6 && !e.ready(5) && result.full.contains("/16"));
            require(result.full.contains("soglia verificata"));
            boolean[] stop={false};
            try {
                GateTest.run(e,0,tokenizer,dir,hash,()->stop[0],
                        s->{if (s.contains("Generazione")) stop[0]=true;},()->0,()->4096,s->{});
                throw new AssertionError("stop");
            } catch (IllegalStateException expected) { require(stop[0] && !e.ready(5)); }
            // Force a protection stop after the isolated sample. The app
            // must keep its result, capture live diagnostics and close.
            int[] reserve={4096},decode={0};
            e.protect(new PressureGuard(()->reserve[0],()->0));
            try {
                GateTest.run(e,0,tokenizer,dir,hash,()->false,
                    s->{if (s.contains("Generazione")) { reserve[0]=0; decode[0]++; }},
                    ()->0,()->reserve[0],s->snapshot[0]=s);
                throw new AssertionError("pause");
            } catch (PressureGuard.Pause expected) {
                require(!e.ready(5) && decode[0]==1 && snapshot[0].contains("soglia verificata") &&
                        snapshot[0].contains("Prima del rilascio") && !snapshot[0].contains("tok/s"));
            }
            reserve[0]=4096;
            // Also stop from a callback inside the native sample.
            try {
                GateTest.run(e,0,tokenizer,dir,hash,()->false,
                    s->{if (s.contains("riscaldamento")) reserve[0]=0;},
                    ()->0,()->reserve[0],s->snapshot[0]=s);
                throw new AssertionError("callback");
            } catch (PressureGuard.Pause expected) {
                require(!e.ready(5) && !snapshot[0].contains("soglia verificata") && snapshot[0].contains("Prima del rilascio"));
            }
            reserve[0]=4096;
            e.openGateTest(0);
            e.attachQ4(LocalWeights.cache(dir,hash,true),6);
            int[] bad=new int[16];
            Arrays.fill(bad,-1);
            try {
                e.gateReplay(new int[]{10},bad,5,(id,pos)->true);
                throw new AssertionError("bad ids");
            } catch (IllegalStateException expected) { require(expected.getMessage().contains("Token")); }
        }
        System.out.println("PASS paired replay, sample, filters, stop, pressure, isolated state, invalid targets. Conversion updates "+conversions[0]);
    }
}
