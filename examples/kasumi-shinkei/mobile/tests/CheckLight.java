package it.kasumi.shinkei;

import java.util.HashSet;
import java.util.Set;

public final class CheckLight {
    static void require(boolean status) {
        if (!status) throw new AssertionError();
    }
    static void failure(Runnable work) {
        try { work.run(); throw new AssertionError("Missing stop"); }
        catch (IllegalStateException expected) {}
    }
    private static void replay() {
        PressureGuard guard=new PressureGuard(()->2048,()->0);
        guard.begin(0);
        StorageTest.Pass p=new StorageTest.Pass();
        long[] m=new long[16];
        p.begin=1;
        m[3]=1;
        require(guard.observe(40,1000000000L,0));
        p.add(40,1000000000L,m);
        // T2 is a synthetic lower-bound example. T3 reproduces the S24 report.
        m[3]=2; m[11]=8192; m[9]=1200000000L;
        require(guard.observe(41,2200000000L,8192));
        p.add(41,2200000000L,m);
        m[3]=3; m[9]=2000000000L; m[10]=183000000L; m[11]=16000; m[12]=32;
        require(!guard.observe(42,4383000000L,16032));
        try { guard.finish(); throw new AssertionError("guard"); }
        catch (PressureGuard.Pause pause) {
            require(pause.getMessage().contains("T3 · 2183 ms · 16032"));
        }
        String report=p.partial("A1",m,1000,0);
        require(report.contains("T2 ·") && report.contains("8192 / 0") && report.contains("T3 ·") &&
                report.contains("16000 / 32") && report.contains("Nessun confronto"));
        String empty=new StorageTest.Pass().partial("A1",null,-1,0);
        require(!empty.contains("T1 ·") && empty.contains("n.d."));
    }
    public static void main(String[] args) {
        replay();
        int[] saves={0};
        Set<String> cases=new HashSet<>();
        WindowProbe.Sample mock=(cap,pos,order)->{
            require(cases.add(cap+"-"+pos+"-"+order));
            int direct=Math.max(0,Math.min(12,pos+12-3*cap/4));
            return new long[]{960000,1200000,600000,0,0,0,120000,direct};
        };
        LayerTest.Result result=WindowProbe.run(mock,()->false,s->{},()->0,()->2048,s->saves[0]++);
        require(cases.size()==72 && saves[0]==12 && result.summary.contains("72/72") &&
                result.summary.contains("D usa B · -50,0% (4 casi) · D più rapida in 24/24") &&
                result.summary.contains("Controllo · D usa C · -50,0% (6 casi) · D più rapida in 36/36") &&
                result.summary.contains("Cambio C → B · -50,0% (2 casi) · D più rapida in 12/12") &&
                result.summary.contains("B diretta negli stessi casi · -20,0%"));
        // Match the route counts of the 0.26 report, with slow controls
        // and a fault in just one early triplet.
        result=WindowProbe.run((cap,pos,order)->{
            int direct=Math.max(0,Math.min(12,pos+12-3*cap/4));
            return new long[]{750,1000,direct==12 && order<5 ? 600 : 1100,
                    cap==128 && pos==16 && order==0 ? 1 : 0,0,0,200000,direct};
        },()->false,s->{},()->0,()->2048,s->{});
        require(result.summary.contains("20/24") && result.summary.contains("0/35") &&
                result.summary.contains("0/12") && !result.summary.contains("20/71"));
        WindowProbe.Sample dirty=(cap,pos,order)->new long[]{12000,13000,16000,1,0,0,200000,12};
        result=WindowProbe.run(dirty,()->false,s->{},()->0,()->2048,s->{});
        require(result.summary.contains("incerto") && result.summary.contains("0/72"));
        WindowProbe.Sample oneFault=(cap,pos,order)->new long[]{500,1000,order==0 ? 50000 : 800,
                cap==128 && pos==16 && order==0 ? 1 : 0,0,0,200000,0};
        result=WindowProbe.run(oneFault,()->false,s->{},()->0,()->2048,s->{});
        require(result.summary.contains("71/72") && result.summary.contains("12/12") &&
                result.summary.contains("60/71") && result.full.contains("5/6 · fault noti 1"));
        WindowProbe.Sample sparse=(cap,pos,order)->new long[]{500,1000,800,
                cap==128 && pos==16 && order<3 ? 1 : 0,0,0,200000,0};
        result=WindowProbe.run(sparse,()->false,s->{},()->0,()->2048,s->{});
        require(result.summary.contains("69/72") && result.summary.contains("11/12") &&
                result.summary.contains("66/66") && result.full.contains("Dati insufficienti"));
        result=WindowProbe.run(oneFault,()->false,s->{},()->-1,()->2048,s->{});
        require(result.summary.contains("0/72") && result.summary.contains("Nessuna stima"));
        int[] reads={0};
        result=WindowProbe.run(oneFault,()->false,s->{},()->++reads[0]==5 ? 1 : 0,()->2048,s->{});
        require(result.summary.contains("70/72") && result.full.contains("variazioni 1"));
        failure(()->WindowProbe.run(mock,()->true,s->{},()->0,()->2048,s->{}));
        failure(()->WindowProbe.run(mock,()->false,s->{},()->2,()->2048,s->{}));
        failure(()->WindowProbe.run(mock,()->false,s->{},()->0,()->767,s->{}));
        failure(()->WindowProbe.run((cap,pos,order)->null,()->false,s->{},()->0,()->2048,s->{}));
        System.out.println("PASS limits, cancellation, ordering, medians and T3 diagnostics");
        if (args.length==0) return;
        failure(()->Engine.sampleAdaptive(256,16,0));
        failure(()->Engine.sampleAdaptive(128,501,0));
        failure(()->Engine.sampleAdaptive(512,120,6));
        saves[0]=0;
        result=WindowProbe.run(Engine::sampleAdaptive,()->false,s->{},()->0,()->2048,s->saves[0]++);
        require(saves[0]==12 && result.full.contains("90–101 · D usa C → B") &&
                result.full.contains("378–389 · D usa C → B") &&
                result.full.contains("155–166 · D usa B") && result.full.contains("155–166 · D usa C"));
        System.out.println(result.full);
        System.out.println("PASS JNI without model or vocabulary");
    }
}
