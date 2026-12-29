package it.kasumi.shinkei;

import java.io.FileInputStream;
import it.kasumi.shinkei.LayerTest.Battery;

public final class CheckLayers {
    private static void expect(boolean ok) { if (!ok) throw new AssertionError(); }
    public static void main(String[] args) throws Exception {
        Battery a=new Battery(3000000,750,4000), b=new Battery(2000000,500,4000);
        Battery c=new Battery(1000000,250,4000), d=new Battery(-1,500,4000);
        expect(LayerTest.energy(a,b,c).startsWith("225 mJ"));
        expect(LayerTest.energy(a,d,c).startsWith("circa 225 mJ"));
        expect(LayerTest.energy(c,b,a).equals("n.d."));
        expect(LayerTest.energy(a,a,c).equals("n.d."));
        expect(LayerTest.energy(a,null,c).equals("n.d."));
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        try (Engine e=new Engine()) {
            try { e.measureLayer(0); throw new AssertionError(); }
            catch (IllegalStateException expected) {}
            try { LayerTest.run(e,0,tokenizer,()->true,x->{},()->null); throw new AssertionError(); }
            catch (IllegalStateException expected) {}
            expect(!e.ready(5));
            LayerTest.Result result=LayerTest.run(e,0,tokenizer,()->false,System.err::println,()->null);
            String report=result.full;
            expect(result.summary.contains("32/32") && result.summary.contains("Q6_K"));
            System.out.println(report);
            expect(report.contains("32/32") && report.contains("1.400.832/1.400.832"));
            expect(report.contains("\n16 ·") && report.contains("\n36 ·") && !e.ready(5));
            System.out.println("PASS: probe isolation, energy units, 36 layers, 32 tokens, exact INT8 sums");
        }
    }
}
