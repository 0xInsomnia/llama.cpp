package it.kasumi.shinkei;

import java.io.FileInputStream;
import java.util.ArrayList;
import java.util.List;

// Run with the pinned model on stdin. The probe must never change generated IDs.
public final class CheckLab {
    private static void expect(boolean ok) { if (!ok) throw new AssertionError(); }
    public static void main(String[] args) throws Exception {
        expect(Engine.slots(257,256)==512 && Engine.slots(258,256)==1024);
        expect(Engine.slots(513,512)==1024 && Engine.slots(514,512)==1536);
        expect(Engine.slots(1024,512)==1536);
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        int[] prompt=tokenizer.prompt("quanto fa 4+4",false);
        List<Integer> expected=new ArrayList<>();
        try (Engine engine=new Engine()) {
            for (int slots:new int[]{1536,512,1024}) {
                engine.open(0,5,false,slots);
                expect(engine.fits(5,false,512) && engine.fits(5,false,1536)==(slots==1536));
                if (slots==512) {
                    int hinted=engine.hint();
                    expect(hinted>=0 && hinted<=64*1024);
                    System.out.println("Read ahead KiB "+hinted);
                    engine.trial(prompt,true,(id,step)->false);
                    expect(engine.spikes()==null);
                }
                List<Integer> out=new ArrayList<>();
                RunStats stats=new RunStats(engine,new Policy(),5,()->0);
                stats.monitor(()->2048,()->0,true,slots==512);
                engine.trial(prompt,slots==512,(id,step)->{
                    stats.step(id,step);
                    if(id>=0) out.add(id);
                    return true;
                });
                String trace=stats.finish();
                expect(trace.contains("T1 ·") && trace.contains("T32 ·"));
                if (slots==512) System.out.println(trace);
                expect(out.size()==32);
                if (slots==1536) expected.addAll(out);
                expect(expected.equals(out));
                double[] lab=engine.spikes(true);
                if (slots==512) {
                    expect(lab!=null && lab.length==17);
                    for (double t:lab) expect(Double.isFinite(t) && t>=0);
                    expect(lab[0]>0 && lab[1]>0 && lab[2]>0 && lab[3]>0 && lab[3]<100);
                    expect(lab[8]>0 && lab[6]>0 && lab[7]>0 && lab[7]<=100);
                    expect(lab[9]>0 && lab[10]>0 && lab[11]>0 && lab[12]>0 && lab[12]<10);
                    expect(lab[13]<=4 && lab[14]>370 && lab[14]<372 && lab[15]==5);
                    expect(SpikeReport.format(lab).contains("INT8 identiche"));
                    expect(SpikeReport.format(lab).contains("Uscita completa"));
                    expect(engine.fastCounters()[5]==-1 && engine.fastCounters()[8]>0);
                    out.clear();
                    engine.trial(prompt,true,(id,step)->{ if (id>=0) out.add(id); return true; });
                    expect(expected.equals(out) && engine.spikes(false).length==10);
                    System.out.println(SpikeReport.format(lab));
                } else expect(lab==null);
                expect(engine.spikes()==null);
            }
        }
        System.out.println("PASS: capacity boundaries, 32 identical IDs, isolation, real projection and stop");
    }
}
