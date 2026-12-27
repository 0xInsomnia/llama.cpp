package it.kasumi.shinkei;

import java.io.FileInputStream;
import java.util.ArrayList;
import java.util.List;

public final class CheckAdaptive {
    public static void main(String[] args) throws Exception {
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        int[] prompt=tokenizer.prompt("quanto fa 4+4",false);
        Policy auto=new Policy();
        try (Engine engine=new Engine()) {
            engine.open(0,6,false);
            List<Integer> expected=new ArrayList<>();
            for (int mode:new int[]{5,0,0}) {
                List<Integer> output=new ArrayList<>();
                RunStats stats=new RunStats(engine,auto,mode,()->output.size()>=17 ? 2 : 0);
                engine.run(prompt,32,false,(id,step)->{
                    if (id>=0) output.add(id);
                    stats.step(id);
                    return true;
                });
                System.out.println(stats.finish());
                if (mode==5) expected.addAll(output);
                if (output.size()!=32 || !output.equals(expected)) throw new AssertionError();
                if (mode==0 && !stats.active().equals("4 thread")) throw new AssertionError();
            }
        }
        System.out.println("PASS: fixed & adaptive generated identical IDs");
    }
}
