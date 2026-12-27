package it.kasumi.shinkei;

import java.io.FileInputStream;
import java.util.Arrays;

public final class CheckConversation {
    private static void require(boolean valid) { if (!valid) throw new AssertionError(); }

    public static void main(String[] args) throws Exception {
        Bpe bpe=new Bpe(new FileInputStream(args[0]));
        Conversation history=new Conversation();
        Conversation.Turn think=history.begin(bpe,"ciao",false);
        require(!think.accept(17));
        require(!think.accept(151668));
        require(think.accept(23));
        require(think.answer().equals("8"));
        history.commit(think);
        int[] pair=Arrays.copyOf(think.direct,think.direct.length+3);
        pair[pair.length-3]=23;
        pair[pair.length-2]=151645;
        pair[pair.length-1]=198;
        Conversation.Turn next=history.begin(bpe,"ciao",true);
        require(Arrays.equals(pair,Arrays.copyOf(next.prompt,pair.length)));
        history.clear();
        for (int i=0;i<100;i++) {
            Conversation.Turn t=history.begin(bpe,"ciao",true);
            require(t.prompt.length<=1024);
            require(t.prompt.length==Math.min(i,(1024-t.direct.length)/pair.length)*pair.length+t.direct.length);
            if (i==99) require(t.removed==1);
            t.accept(23);
            history.commit(t);
        }
        try {
            history.begin(bpe,new String(new char[1500]).replace((char)0,'7'),true);
            throw new AssertionError("Oversized input accepted");
        } catch (IllegalArgumentException expected) {}
        history.clear();
        require(Arrays.equals(history.begin(bpe,"ciao",true).prompt,bpe.prompt("ciao",true)));
        System.out.println("PASS: history, trim, reset, hidden tokens, input bound");
    }
}
