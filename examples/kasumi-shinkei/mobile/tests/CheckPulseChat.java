package it.kasumi.shinkei;

import java.io.FileInputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Exercise the real chat JNI path, including Fast beyond the old T256 limit. */
public final class CheckPulseChat {
    private static void require(boolean valid,String message) {
        if (!valid) throw new AssertionError(message);
    }
    private static int[] shortReply(Engine e,int[] prompt,int expectedSkip) {
        List<Integer> ids=new ArrayList<>();
        int skip=e.fastChat(prompt,12,true,0,(id,step)->{
            if (id>=0) {
                ids.add(id);
                if (ids.size()==4) e.useThreads(4);
                if (ids.size()==9) e.useThreads(5);
            }
            return true;
        });
        long[] m=e.counters();
        require(skip==expectedSkip && ids.size()==12,"unexpected prefix or EOS");
        require(m[18]==11 && m[21]==11*2432,"call count");
        require(e.pulseProfile()==4 ? m[19]>0 && m[20]>0 : m[19]==0 && m[20]==0,"sparsity");
        return ids.stream().mapToInt(Integer::intValue).toArray();
    }
    public static void main(String[] args) throws Exception {
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        Conversation session=new Conversation();
        Conversation.Turn turn=session.begin(tokenizer,
            "Write a complete Python command line task manager with add, delete, save, load, list, search and edit commands. Include robust error handling and unit tests. Give the complete source code in one code block.",true,"");
        int[] prompt=turn.prompt;
        int slots=Engine.slots(prompt.length,Conversation.OUTPUT);
        require(slots==1024 && Conversation.OUTPUT==512 && Engine.slots(1024,512)==1536,"context");
        try (Engine e=new Engine()) {
            e.openPulse(0,5,slots,3);
            int[] dense=shortReply(e,prompt,0);
            e.openPulse(0,5,slots,4);
            require(e.wide() && !e.cached() && !e.compact(),"profile");
            require(Arrays.equals(dense,shortReply(e,prompt,0)),"INT8 mismatch");
            int[] next=Arrays.copyOf(prompt,prompt.length+dense.length+3);
            System.arraycopy(dense,0,next,prompt.length,dense.length);
            shortReply(e,next,prompt.length+dense.length-1);
            e.fastChat(prompt,16,false,0,(id,step)->id<0 || e.fastCounters()[18]<3);
            require(Arrays.equals(dense,shortReply(e,prompt,0)),"cancellation");
            RunStats stats=new RunStats(e,new Policy(),5,()->0);
            e.fastChat(prompt,Conversation.OUTPUT,false,0,(id,step)->{
                if (id>=0) turn.accept(id);
                return true;
            });
            long[] m=e.counters();
            System.out.println(turn.answer().substring(0,Math.min(80,turn.answer().length())));
            System.out.println("Fast tokens="+turn.count+" visible="+turn.visible);
            System.out.println(stats.finish());
            require(turn.count>256 && turn.count<=512 && turn.visible>256,"short Fast answer");
            require(m[18]>=turn.count-1 && m[18]<=turn.count && m[21]==m[18]*2432,"long counts");
            require(m[19]>0 && m[20]>0 && m[19]<=m[21] && m[20]<=m[21],"long sparse");
            e.openWide(0,5,slots);
            require(e.pulseProfile()==0 && e.fastCounters()[18]==0,"isolation");
        }
        System.out.println("PASS live INT8 groups, thread changes, reuse, cancellation, Fast and profile isolation");
    }
}
