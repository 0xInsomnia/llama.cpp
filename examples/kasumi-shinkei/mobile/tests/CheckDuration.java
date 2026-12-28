package it.kasumi.shinkei;

import java.io.FileInputStream;
import java.util.ArrayList;
import java.util.List;

// Pinned model on stdin. The report never includes generated text.
public final class CheckDuration {
    public static void main(String[] args) throws Exception {
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        int[] prompt=tokenizer.prompt("quanto fa 4+4",false);
        try (Engine engine=new Engine()) {
            engine.open(0,5,false,512);
            engine.warmUp(prompt,(id,step)->true);
            List<Integer> ids=new ArrayList<>();
            for (int limit:new int[]{32,128}) {
                List<Integer> actual=new ArrayList<>();
                RunStats run=new RunStats(engine,new Policy(),5,()->0);
                run.monitor(()->2500,()->0,limit,true);
                Timing timing=new Timing();
                engine.trial(prompt,limit,limit==128,(id,step)->{
                    if(id>=0) { timing.token(); actual.add(id); }
                    run.step(id,step);
                    return true;
                });
                System.out.println(timing.summary());
                String report=run.finish();
                System.out.println(report);
                if (actual.size()!=limit || !report.contains("T"+limit+" ·") ||
                       !report.contains("P95") || !report.contains("Uscita e scelta"))
                    throw new AssertionError("Incomplete report");
                if (limit==32) ids=actual;
                else if (!ids.equals(actual.subList(0,32)) || !report.contains("Primi / ultimi"))
                    throw new AssertionError("Different prefix");
            }
            double[] lab=engine.spikes(true);
            if (lab==null || lab.length!=16 || lab[13]<0 || lab[13]>4 || engine.spikes()!=null)
                throw new AssertionError("Extended experiment");
            System.out.println(SpikeReport.format(lab));
            engine.trial(prompt,128,true,(id,step)->false);
            if (engine.spikes()!=null) throw new AssertionError("Incomplete capture");
            System.out.println("PASS: 128-token stability trial, 32-token prefix, full output and stop");
        }
    }
}
