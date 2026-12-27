package it.kasumi.shinkei;

import java.io.FileInputStream;
import java.util.ArrayList;
import java.util.List;

public final class CheckAdaptive {
    public static void main(String[] args) throws Exception {
        if (Timing.median(17,8,2)!=8 || Timing.median(2,17,8)!=8 || Timing.median(8,8,2)!=8)
            throw new AssertionError("Medians");
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        int[] prompt=tokenizer.prompt("quanto fa 4+4",false);
        Policy auto=new Policy();
        try (Engine engine=new Engine()) {
            engine.open(0,6,false);
            List<Integer> expected=new ArrayList<>();
            engine.preferFast(true);
            engine.useThreads(5);
            engine.warmUp(prompt,(id,step)->true);
            if (engine.counters()[3]!=1 || engine.counters()[6]!=4) throw new AssertionError("Warm-up");
            engine.preferFast(false);
            // Interrupt after one completed block without relying on a
            // listener returning false, then verify the prefix is invalidated.
            int[] calls={0};
            engine.run(prompt,32,false,(id,step)->{
                calls[0]++;
                engine.stop();
                return true;
            });
            if (calls[0]!=1 || engine.run(prompt,1,true,(id,step)->true)!=0)
                throw new AssertionError("Interrupted block was reused");
            for (int mode:new int[]{5,0,0}) {
                List<Integer> output=new ArrayList<>();
                RunStats stats=new RunStats(engine,auto,mode,()->output.size()>=17 ? 2 : 0);
                engine.run(prompt,32,false,(id,step)->{
                    if (id>=0) output.add(id);
                    stats.step(id,step);
                    return true;
                });
                System.out.println(stats.finish());
                if (engine.counters()[6]!=4*((prompt.length-1)/4) || engine.counters()[3]!=32)
                    throw new AssertionError("Unexpected prefill/projection count");
                if (mode==5) expected.addAll(output);
                if (output.size()!=32 || !output.equals(expected)) throw new AssertionError();
                if (mode==0 && !stats.active().equals("4 thread")) throw new AssertionError();
            }
        }
        System.out.println("PASS: fixed & adaptive generated identical IDs");
    }
}
