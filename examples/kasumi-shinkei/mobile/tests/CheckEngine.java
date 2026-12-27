package it.kasumi.shinkei;

import java.io.*;
import java.util.Arrays;

/** Desktop JNI integration test. Redirect stdin from the model. */
public final class CheckEngine {
    static Bpe bpe;
    static final Conversation chat=new Conversation();

    static void require(boolean valid) {
        if (!valid) throw new AssertionError();
    }

    static Conversation.Turn ask(Engine engine,String q,boolean fast,boolean cached) {
        Conversation.Turn turn=chat.begin(bpe,q,fast);
        int reused=engine.run(turn.prompt,512,true,(id,step)->{
            if (id>=0) turn.accept(id);
            return true;
        });
        require((reused>0)==cached);
        require(!turn.answer().isEmpty());
        System.out.println("reuse="+reused+" tokens="+turn.count+" answer="+turn.answer());
        chat.commit(turn);
        return turn;
    }

    public static void main(String[] args) throws Exception {
        bpe=new Bpe(new FileInputStream(args[0]));
        try (Engine e=new Engine()) {
            e.open(0,4);
            require(e.ready(4));
            String q="quanto fa 4+4";
            Conversation.Turn first=ask(e,q,true,false);
            require(first.answer().contains("8"));
            Conversation.Turn next=ask(e,"E se aggiungo 1? Rispondi solo col numero.",true,true);
            require(next.answer().contains("9"));
            chat.clear();
            Conversation.Turn again=ask(e,q,true,false);
            require(first.answer().equals(again.answer()));
            chat.clear();
            int[] ids=bpe.prompt(q,false);
            int[] reference=new int[32];
            for (int i=0;i<3;i++) {
                int[] out=new int[32], count={0};
                require(e.run(ids,32,false,(id,step)->{
                    if (id>=0) out[count[0]++]=id;
                    return true;
                })==0);
                require(count[0]==32);
                if (i>0) require(Arrays.equals(reference,out));
                reference=out;
            }
            e.run(ids,32,false,(id,step)->false);
            require(e.run(ids,1,true,(id,step)->true)==0);
            e.open(0,2);
            require(!e.ready(4) && e.ready(2));
            require(ask(e,q,false,false).answer().contains("8"));
            System.out.println("PASS");
        }
    }
}
