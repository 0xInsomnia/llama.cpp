package it.kasumi.shinkei;

import java.io.*;
import java.util.Arrays;

/** On the host, redirect stdin from the pinned GGUF. Report differences, never assume FP16 parity. */
public final class CheckCompact {
    private static void require(boolean value) { if (!value) throw new AssertionError(); }
    private static final String[] prompts={
        "quanto fa 4+4",
        "Qual è la capitale della Francia? Rispondi solo col nome.",
        "Traduci in italiano: The blue door is closed.",
        "Una barra di 120 mm viene divisa in tre pezzi uguali, senza scarti. Quanto misura ogni pezzo?",
        "Descrivi in italiano a cosa serve il mandrino di una fresatrice.",
        "quanto fa 4+4"
    };
    public static void main(String[] args) throws Exception {
        Bpe bpe=new Bpe(new FileInputStream(args[0]));
        int[][] reference=new int[prompts.length][];
        int identical=0;
        // Reverse the order of the two modes across invocations if benchmarking.
        for (int pass=0;pass<2;pass++) {
            boolean small=(pass==1) != (args.length>1);
            try (Engine e=new Engine()) {
                e.open(0,5,false,512,false,small);
                require(e.compact()==small);
                e.useThreads(5);
                for (int i=0;i<prompts.length;i++) {
                    int[] ids=new int[i==4 ? 64 : 32], count={0};
                    int[] prompt=bpe.prompt(prompts[i],i!=5);
                    long start=System.nanoTime();
                    require(e.run(prompt,ids.length,false,(id,step)->{
                        if (id>=0) ids[count[0]++]=id;
                        return true;
                    })==0);
                    require(count[0]>0);
                    int[] seq=Arrays.copyOf(ids,count[0]);
                    if (pass==0) reference[i]=seq;
                    boolean match=Arrays.equals(reference[i],seq);
                    if (pass==1 && match) identical++;
                    ByteArrayOutputStream text=new ByteArrayOutputStream();
                    for (int id:seq) text.write(bpe.piece(id));
                    System.out.printf("small=%b sample=%d n=%d time=%.2f same=%b hash=%d %s%n",small,i,
                        count[0],(System.nanoTime()-start)/1e9,match,Arrays.hashCode(seq),
                        text.toString("UTF-8").replace('\n',' '));
                }
                int[] q=bpe.prompt(prompts[0],true);
                e.run(q,10,true,(id,step)->id<0);
                require(e.run(q,2,true,(id,step)->true)==0);
            }
        }
        System.out.println("PASS modes, reset and cancellation. Identical sequences: "+identical+"/"+prompts.length);
    }
}
