package it.kasumi.shinkei;

import java.io.*;
import java.security.*;
import java.util.Locale;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/** Exact pins for the verified mobile base and the single optional output adapter. */
final class OutputLora {
    static final String ASSET="kasumi-it-01.safetensors";
    static final String BASE="f140b20da582b2fe2ec72a29e54df7143885113a361cbe4e5eccccecf5c1e0d5";
    static final String SHA="b12a8fef70b1da4e8b507d4bca37b4144215546c3ae6eb1b8992b91c8153905e";
    static final int SIZE=4944216;

    // The caller independently verifies the GGUF before passing its digest.
    static byte[] read(String base,Parts.Source source) throws IOException {
        if (!BASE.equals(base)) throw new IOException("LoRA IT incompatibile con il GGUF");
        byte[] raw=new byte[SIZE];
        try (DataInputStream input=new DataInputStream(source.open())) {
            input.readFully(raw);
            if (input.read()!=-1) throw new IOException("Dimensione LoRA IT non valida");
        } catch (EOFException e) { throw new IOException("LoRA IT incompleto",e); }
        try {
            if (!SHA.equals(Parts.hex(MessageDigest.getInstance("SHA-256").digest(raw))))
                throw new IOException("Impronta LoRA IT non valida");
        } catch (NoSuchAlgorithmException e) { throw new IOException("Impossibile verificare il LoRA",e); }
        return raw;
    }

    static int effective(boolean enabled,int amount,boolean fast,boolean gpu,int profile,boolean chat) {
        if (amount<0 || amount>100) throw new IllegalArgumentException("Intensità fuori intervallo");
        return enabled && fast && !gpu && profile==0 && chat ? amount : 0;
    }

    static String label(int percent) {
        return String.format(Locale.ITALY,"%.2f",percent/100.0);
    }
    static final int LIMIT=96;

    // No calls to chat.commit, no retained KV prefix and no saved reports.
    static boolean compare(Engine engine,Bpe bpe,String system,String question,
            BooleanSupplier stop,Consumer<String> progress,Consumer<String> display,StringBuilder report) {
        return compare(engine,bpe,levels(system),question,stop,progress,display,report);
    }

    static final class Trial {
        final String system,title;
        final int amount;
        Trial(String name,String system,int amount) {
            if (amount<0 || amount>100) throw new IllegalArgumentException("Intensità non valida");
            this.system=system;
            this.amount=amount;
            title=name+"LoRA IT · "+label(amount);
        }
    }

    static Trial[] levels(String system) {
        return new Trial[]{new Trial("",system,0),new Trial("",system,50),new Trial("",system,100)};
    }

    static Trial[] styles(int level) {
        return new Trial[]{new Trial("Libera · ",Conversation.FREE,level),
                           new Trial("Scena · ",Conversation.SCENE,level)};
    }

    static int capacity(Bpe bpe,Trial[] trials,String question) {
        int needed=0;
        for (Trial t:trials) {
            Conversation.Turn turn=new Conversation().begin(bpe,question,true,t.system);
            needed=Math.max(needed,Engine.slots(turn.prompt.length,LIMIT));
        }
        return needed;
    }

    static boolean compare(Engine engine,Bpe bpe,Trial[] trials,String question,
            BooleanSupplier stop,Consumer<String> progress,Consumer<String> display,StringBuilder report) {
        for (Trial trial:trials) {
            if (stop.getAsBoolean()) return false;
            if (trial.amount!=0 && !engine.hasLora()) throw new IllegalStateException("LoRA IT non caricato");
            String name=trial.title;
            Conversation.Turn turn=new Conversation().begin(bpe,question,true,trial.system);
            String prefix=report.toString()+"\n\n"+name+"\n";
            display.accept(prefix);
            progress.accept(name+" · Lettura…");
            boolean[] interrupted={false};
            int reused=engine.fastChat(turn.prompt,LIMIT,false,trial.amount,(id,pos)->{
                if (stop.getAsBoolean()) { interrupted[0]=true; return false; }
                if (id>=0) {
                    if (turn.accept(id)) {
                        String value=turn.answer();
                        if (!value.endsWith("\uFFFD")) display.accept(prefix+value);
                    }
                    progress.accept(name+" · "+turn.count+" / "+LIMIT);
                }
                return true;
            });
            if (reused!=0) throw new IllegalStateException("Confronto LoRA non indipendente");
            String answer=turn.answer();
            report.append("\n\n").append(name).append(" · ").append(turn.count).append(" token\n")
                .append(answer.isEmpty() ? "—" : answer);
            if (interrupted[0] || stop.getAsBoolean()) return false;
            if (turn.count==LIMIT) report.append(" [limite raggiunto]");
            display.accept(report.toString());
        }
        return true;
    }

    private OutputLora() {}
}
