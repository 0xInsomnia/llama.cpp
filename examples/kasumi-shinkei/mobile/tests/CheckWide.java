package it.kasumi.shinkei;

import java.io.FileInputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Real-model JNI coverage for prompt sizes, interruption and exact prefix reuse. */
public final class CheckWide {
    private static void require(boolean value,String what) {
        if (!value) throw new AssertionError(what);
    }
    private static int run(Engine e,int[] prompt,int skip,boolean wide) {
        List<Integer> positions=new ArrayList<>();
        int[] token={-1};
        int reused=e.run(prompt,1,skip!=0,(id,step)->{
            if (id<0) positions.add(step);
            else token[0]=id;
            if (step==8) e.useThreads(4);
            return true;
        });
        require(token[0]>=0 && reused==Math.max(0,skip),"output/prefix");
        int remaining=prompt.length-reused-1,unit=wide ? 2 : 4;
        long[] m=e.counters();
        require(m[6]==remaining/unit*unit && m[3]==1,"prefill/head");
        require(m[16]==(wide ? remaining/8 : 0) && m[17]==(wide ? remaining%4/2 : 0),"blocks");
        int cursor=reused;
        for (int position:positions) {
            int left=prompt.length-1-cursor;
            cursor+=wide && left>=8 ? 8 : left>=4 ? 4 : wide && left>=2 ? 2 : 1;
            require(cursor==position,"step");
        }
        require(cursor==prompt.length-1,"final token");
        return token[0];
    }
    public static void main(String[] args) throws Exception {
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        int[] ids=tokenizer.prompt("Dimmi quanto fa quattro più quattro e spiega il calcolo. Fai anche un secondo esempio sullo stesso argomento.",false);
        require(ids.length>=28,"fixture");
        int[] sizes={1,2,3,4,5,7,8,9,10,11,13,15,16,17};
        try (Engine e=new Engine()) {
            int[] reference=new int[sizes.length];
            e.open(0,5,false,512);
            for (int i=0;i<sizes.length;i++) reference[i]=run(e,Arrays.copyOf(ids,sizes[i]),0,false);
            e.openWide(0,5,512);
            require(e.wide() && !e.compact(),"wide open");
            for (int i=0;i<sizes.length;i++) {
                e.useThreads(5);
                require(run(e,Arrays.copyOf(ids,sizes[i]),0,true)==reference[i],"length "+sizes[i]);
            }
            run(e,Arrays.copyOf(ids,28),17,true);
            int[] calls={0};
            e.run(ids,1,false,(id,step)->{
                require(id<0 && step==8,"cancel at eight");
                ++calls[0];
                return false;
            });
            require(calls[0]==1 && run(e,Arrays.copyOf(ids,17),-1,true)==reference[sizes.length-1],"abort/reset");
            for (int slots:new int[]{1024,1536}) {
                e.openWide(0,5,slots);
                require(e.capacity()==slots && e.wide(),"resize");
                run(e,Arrays.copyOf(ids,15),0,true);
            }
            e.openWindowTest(0,false);
            require(!e.wide() && e.capacity()==512,"lab graph isolation");
            run(e,Arrays.copyOf(ids,15),0,false);
        }
        System.out.println("PASS 14 lengths, 3 capacities, thread change, reuse, cancellation and lab isolation");
    }
}
