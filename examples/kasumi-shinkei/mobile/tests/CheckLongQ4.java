package it.kasumi.shinkei;
import java.io.File;
import java.io.FileInputStream;

/** Free generation through the chat JNI entry point. Use a prebuilt cache. */
public final class CheckLongQ4 {
    public static void main(String[] args) throws Exception {
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        Conversation session=new Conversation();
        Conversation.Turn turn=session.begin(tokenizer,
            "Write a complete Python command line task manager with add, delete, save, load, list, search and edit commands. Include robust error handling and unit tests. Give the complete source code in one code block.",true,Conversation.FREE);
        int[] prompt=turn.prompt;
        int slots=Engine.slots(prompt.length,Conversation.OUTPUT);
        try (Engine e=new Engine()) {
            e.protect(new PressureGuard(()->4096,()->0));
            e.openWide(0,5,slots);
            if (!LocalWeights.attach(e,new File(args[1]),args[2],()->false,s->{},6)) throw new AssertionError();
            e.useThreads(5);
            e.fastChat(prompt,Conversation.OUTPUT,true,0,(id,step)->{
                if (id>=0) turn.accept(id);
                return true;
            });
            long[] m=e.counters();
            System.out.printf("G prompt=%d capacity=%d generated=%d visible=%d skipped=%d/%d\n",prompt.length,slots,turn.count,turn.visible,m[19],m[21]);
            if (turn.count<=256 || turn.visible<=256 || m[18]<255 || m[19]<1 || m[21]!=m[18]*36*9728)
                throw new AssertionError("short reply or invalid event counters");
        }
    }
}
