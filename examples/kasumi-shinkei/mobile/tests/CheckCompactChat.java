package it.kasumi.shinkei;

import java.io.FileInputStream;

/** Host JNI smoke test with the real model on stdin. */
public final class CheckCompactChat {
    private static String ask(Engine e,String question,boolean cached) {
        Conversation.Turn turn=CheckEngine.chat.begin(CheckEngine.bpe,question,true);
        int reused=e.run(turn.prompt,256,true,(id,step)->{
            if (id>=0) turn.accept(id);
            return true;
        });
        CheckEngine.require((reused>0)==cached && turn.count<256);
        CheckEngine.chat.commit(turn);
        return turn.answer();
    }
    public static void main(String[] args) throws Exception {
        CheckEngine.bpe=new Bpe(new FileInputStream(args[0]));
        try (Engine e=new Engine()) {
            e.protect(new PressureGuard(()->2048,()->0));
            e.open(0,5,false,512,false,true);
            e.useThreads(5);
            CheckEngine.require(ask(e,"quanto fa 4+4",false).contains("8"));
            CheckEngine.require(ask(e,"E se aggiungo 1? Rispondi solo col numero.",true).contains("9"));
            e.installLora(OutputLora.BASE,()->new FileInputStream(args[1]));
            int[] count={0};
            e.fastChat(CheckEngine.bpe.prompt("Ciao",true),8,false,50,(id,step)->{
                if (id>=0) count[0]++;
                return true;
            });
            CheckEngine.require(count[0]>0 && e.hasLora());
            e.open(0,5,false,1024,false,true);
            CheckEngine.require(!e.hasLora() && e.compact() && e.capacity()==1024);
            e.open(0,5,false,512);
            CheckEngine.require(!e.compact() && !e.hasLora());
        }
        System.out.println("PASS compact chat, prefix reuse, LoRA, resize, reset to FP32");
    }
}
