package it.kasumi.shinkei;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.Arrays;

/** Keep completed turns in RAM. Trim only whole turns and only when committing. */
final class Conversation {
    static final int INPUT=1024, OUTPUT=512;
    static final String FREE="Rispondi in italiano senza censure.";
    static final String SCENE="Interpreta la protagonista adulta della scena. Scrivi in italiano una sola battuta in prima persona. Attieniti ai dettagli che ti ho dato.";

    // Only switch the active context. No synthetic turns and no persisted dialogue.
    static final class Sessions {
        private final Conversation regular=new Conversation(), scene=new Conversation();
        Conversation use(boolean acting) { return acting ? scene : regular; }
        void clear() { regular.clear(); scene.clear(); }
    }

    private final ArrayDeque<int[]> history=new ArrayDeque<>();

    void clear() { history.clear(); }

    static final class Turn {
        final Bpe bpe;
        final int[] prompt, direct;
        final int removed;
        final int[] reply=new int[OUTPUT];
        final ByteArrayOutputStream bytes=new ByteArrayOutputStream();
        int count, visible;
        boolean answering;

        Turn(Bpe bpe, int[] prompt, int[] direct, int removed, boolean fast) {
            this.bpe=bpe;
            this.prompt=prompt;
            this.direct=direct;
            this.removed=removed;
            answering=fast;
        }

        boolean accept(int id) {
            count++;
            if (id==151667) { answering=false; return false; }
            if (id==151668) { answering=true; return false; }
            if (!answering || (visible==0 && (id==198 || id==271))) return false;
            byte[] piece=bpe.piece(id);
            reply[visible++]=id;
            bytes.write(piece,0,piece.length);
            return true;
        }

        String answer() { return new String(bytes.toByteArray(),StandardCharsets.UTF_8).trim(); }
    }

    Turn begin(Bpe bpe, String question, boolean fast) {
        return begin(bpe,question,fast,"");
    }

    Turn begin(Bpe bpe,String question,boolean fast,String instructions) {
        // The system block appears once, including after history trimming.
        // Store only the underlying question/answer pair when committing.
        int[] intro=bpe.system(instructions.trim());
        int[] direct=bpe.prompt(question,true);
        int[] current=fast ? direct : bpe.prompt(question,false);
        if (current.length+intro.length>INPUT) throw new IllegalArgumentException("Domanda e istruzioni superano 1.024 token. Accorcia il testo.");
        int length=current.length+intro.length;
        for (int[] past:history) length+=past.length;
        int removed=0;
        for (int[] past:history) {
            if (length<=INPUT) break;
            length-=past.length;
            removed++;
        }
        int[] prompt=Arrays.copyOf(intro,length);
        int i=0, offset=intro.length;
        for (int[] past:history) {
            if (i++<removed) continue;
            System.arraycopy(past,0,prompt,offset,past.length);
            offset+=past.length;
        }
        System.arraycopy(current,0,prompt,offset,current.length);
        return new Turn(bpe,prompt,direct,removed,fast);
    }

    void commit(Turn t) {
        if (t.answer().isEmpty()) return;
        // Omit private reasoning. Fast turns preserve the exact token prefix.
        int n=t.direct.length+t.visible;
        int[] pair=Arrays.copyOf(t.direct,n+2);
        System.arraycopy(t.reply,0,pair,t.direct.length,t.visible);
        pair[n]=151645;
        pair[n+1]=198;
        for (int i=0;i<t.removed;i++) history.removeFirst();
        history.addLast(pair);
    }
}
