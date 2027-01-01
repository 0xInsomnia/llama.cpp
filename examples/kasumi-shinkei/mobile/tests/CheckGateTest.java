package it.kasumi.shinkei;

import java.io.*;
import java.util.Arrays;

public final class CheckGateTest {
    private static void require(boolean ok) {
        if (!ok) throw new AssertionError();
    }
    private static void filters() {
        GateTest.Pass[] all=new GateTest.Pass[6];
        require(GateTest.summary(all).contains("incerto"));
        for (int i=0;i<6;i++) {
            GateTest.Pass a=all[i]=new GateTest.Pass();
            a.n=16;
            a.first=1000;
            a.last=a.first+3000000000L;
        }
        require(GateTest.summary(all).contains("5,00"));
        all[2].faults=1;
        require(GateTest.summary(all).contains("incerto"));
        all[2].faults=0;
        all[3].thermal=1;
        require(GateTest.summary(all).contains("incerto"));
        all[3].thermal=0;
        all[3].ids[0]=1;
        require(GateTest.summary(all).contains("incerto"));
        for (GateTest.Pass a:all) a.start=a.thermal=-1;
        require(GateTest.summary(all).contains("incerto"));
    }
    public static void main(String[] args) throws Exception {
        filters();
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        File dir=new File(args[1]);
        String hash=args[2];
        int[] parts={0},conversions={0};
        try (Engine e=new Engine()) {
            e.protect(new PressureGuard(()->4096,()->0));
            LayerTest.Result result=GateTest.run(e,0,tokenizer,dir,hash,()->false,
                    s->{if (s.endsWith("%")) conversions[0]++;},()->0,()->4096,
                    s->{parts[0]++;});
            System.out.println(result.full);
            require(parts[0]==7 && !e.ready(5) && result.full.contains("/16"));
            boolean[] stop={false};
            try {
                GateTest.run(e,0,tokenizer,dir,hash,()->stop[0],
                        s->{if (s.contains("Generazione")) stop[0]=true;},()->0,()->4096,s->{});
                throw new AssertionError("stop");
            } catch (IllegalStateException expected) { require(stop[0] && !e.ready(5)); }
            e.openWide(0,5,1024);
            int[] bad=new int[16];
            Arrays.fill(bad,-1);
            try {
                e.gateReplay(new int[]{10},bad,(id,pos)->true);
                throw new AssertionError("bad ids");
            } catch (IllegalStateException expected) { require(expected.getMessage().contains("Token")); }
        }
        System.out.println("PASS paired replay, filters, stop, isolated state, invalid targets. Conversion updates "+conversions[0]);
    }
}
