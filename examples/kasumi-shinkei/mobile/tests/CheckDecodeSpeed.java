package it.kasumi.shinkei;

import java.io.FileInputStream;
import java.util.Arrays;

/** Host only. Use separate processes for the two native libraries. */
public final class CheckDecodeSpeed {
    public static void main(String[] args) throws Exception {
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        int[] prompt=tokenizer.prompt("quanto fa 4+4",false);
        int[] ids=new int[32], n={0};
        long[] times=new long[32];
        try (Engine e=new Engine()) {
            e.open(0,5,false,512);
            e.useThreads(5);
            e.warmUp(prompt,(id,pos)->true);
            long start=System.nanoTime();
            e.run(prompt,ids.length,false,(id,pos)->{
                if (id>=0) {
                    times[n[0]]=System.nanoTime();
                    ids[n[0]++]=id;
                }
                return true;
            });
            if (n[0]!=32) throw new AssertionError();
            System.out.printf("%.6f %.6f %.6f %s%n",(times[31]-start)/1e9,(times[0]-start)/1e9,
                    (times[31]-times[0])/1e9,Arrays.toString(ids));
        }
    }
}
