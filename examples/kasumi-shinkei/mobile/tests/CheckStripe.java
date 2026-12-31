package it.kasumi.shinkei;

import java.io.FileInputStream;
import java.util.concurrent.atomic.AtomicBoolean;

public final class CheckStripe {
    private static void expect(boolean ok) { if (!ok) throw new AssertionError(); }
    public static void main(String[] args) throws Exception {
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        int[] prompt=tokenizer.prompt("quanto fa 4+4",false);
        expect(StripeTest.delta("C / B",100,80,100,110).contains("-5,00% · più rapido in 1/2"));
        try (Engine e=new Engine()) {
            try { StripeTest.run(e,0,tokenizer,()->true,x->{},()->null,()->0,()->2800,x->{}); throw new AssertionError(); }
            catch (IllegalStateException expected) {}
            expect(!e.ready(5));
            try { StripeTest.run(e,0,tokenizer,()->false,x->{},()->null,()->0,()->767,x->{}); throw new AssertionError(); }
            catch (IllegalStateException expected) { expect(expected.getMessage().contains("Memoria")); }
            e.open(0,5,false,512,true);
            try { e.stripes(true); throw new AssertionError(); }
            catch (IllegalStateException expected) {}
            try { e.stripePass(prompt,1,new int[32],(t,s)->true); throw new AssertionError(); }
            catch (IllegalStateException expected) {}
            e.warmUp(prompt,(id,pos)->false);
            try { e.stripes(true); throw new AssertionError(); }
            catch (IllegalStateException expected) {}
            e.close();
            AtomicBoolean abort=new AtomicBoolean();
            try {
                StripeTest.run(e,0,tokenizer,abort::get,
                    x->{if (x.startsWith("B1 · 8/")) abort.set(true);},()->null,()->0,()->2800,x->{});
                throw new AssertionError();
            } catch (IllegalStateException expected) {
                expect(abort.get() && !e.ready(5));
            }
            String[] last={""};
            LayerTest.Result result=StripeTest.run(e,0,tokenizer,()->false,
                    x->{},()->null,()->0,()->2800,x->last[0]=x);
            System.out.println(result.full);
            expect(!e.ready(5) && last[0].contains("A2 · ") && result.full.startsWith(last[0]));
            expect(result.full.split("62/62",-1).length==5);
            expect(result.full.contains("L03 / L04") && !result.full.contains("L18"));
            expect(result.summary.contains("con preparazione") && result.full.contains("5120/5120") && !result.full.contains("calibrazione"));
            expect(result.full.split("Gruppi saltati",-1).length==3);
            expect(result.full.split("Energia telefono · n.d.",-1).length==7);
            expect(result.summary.contains("Scelte uguali B e A1 · 64/64") && result.summary.contains("Scelte uguali B e C · 64/64") && !result.summary.contains("Attenzione"));
            System.out.println("PASS: fixed inputs, isolation, interrupted B, six complete runs, matched B/C");
        }
    }
}
