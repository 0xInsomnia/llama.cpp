package it.kasumi.shinkei;

import java.io.FileInputStream;
import java.util.Arrays;

/** Template, history and A/B checks. Optional argument for the JNI smoke test. */
public final class CheckScene {
    private static void expect(boolean v) { if (!v) throw new AssertionError(); }
    private static int[] next(Conversation c,Bpe b,boolean acting) {
        return c.begin(b,"Come stai?",true,acting ? Conversation.SCENE : Conversation.FREE).prompt;
    }

    public static void main(String[] args) throws Exception {
        Bpe b=new Bpe(new FileInputStream(args[0]));
        Conversation.Sessions sessions=new Conversation.Sessions();
        Conversation normal=sessions.use(false), scene=sessions.use(true);
        int[] empty=next(normal,b,false),fresh=next(scene,b,true);
        expect(!Arrays.equals(empty,fresh));
        Conversation.Turn t=normal.begin(b,"4 + 4?",true,Conversation.FREE);
        t.accept(23);
        normal.commit(t);
        int[] before=next(normal,b,false);
        expect(before.length>empty.length && Arrays.equals(next(scene,b,true),fresh));
        t=scene.begin(b,"Interpreta una fotografa.",true,Conversation.SCENE);
        t.accept(21);
        scene.commit(t);
        expect(Arrays.equals(before,next(sessions.use(false),b,false)));
        expect(next(sessions.use(true),b,true).length>fresh.length);
        sessions.clear();
        expect(Arrays.equals(empty,next(normal,b,false)) && Arrays.equals(fresh,next(scene,b,true)));
        for (int n=0;n<=100;n++) {
            OutputLora.Trial[] pair=OutputLora.styles(n);
            expect(pair.length==2 && pair[0].amount==n && pair[1].amount==n);
            expect(pair[0].system.equals(Conversation.FREE) && pair[1].system.equals(Conversation.SCENE));
            expect(pair[0].title.startsWith("Libera") && pair[1].title.startsWith("Scena"));
        }
        try {
            OutputLora.styles(101);
            throw new AssertionError("Invalid level");
        } catch (IllegalArgumentException expected) {}
        OutputLora.Trial[] sweep=OutputLora.levels(Conversation.SCENE);
        for (int i=0;i<3;i++) expect(sweep[i].system.equals(Conversation.SCENE) && sweep[i].amount==i*50);
        String digits=new String(new char[380]).replace((char)0,'7');
        OutputLora.Trial[] pair=OutputLora.styles(100);
        int full=OutputLora.capacity(b,pair,digits);
        expect(full==1024 && OutputLora.capacity(b,new OutputLora.Trial[]{pair[0]},digits)==512);
        try {
            OutputLora.capacity(b,pair,digits+digits+digits);
            throw new AssertionError("Input bound");
        } catch (IllegalArgumentException expected) {}
        System.out.println("PASS: independent contexts, reset, all slider levels, longest input and profile labels");
        if (args.length<2) return;
        try (Engine e=new Engine()) {
            e.open(0,5,false,512);
            String q="Hai trovato la mia sciarpa sul treno. Cosa mi dici?";
            StringBuilder output=new StringBuilder();
            expect(!OutputLora.compare(e,b,pair,q,()->true,x->{},x->{},output));
            expect(output.length()==0);
            e.installLora(OutputLora.BASE,()->new FileInputStream(args[1]));
            expect(OutputLora.compare(e,b,pair,q,()->false,x->{},x->{},output));
            expect(output.indexOf(pair[0].title)>=0 && output.indexOf(pair[1].title)>output.indexOf(pair[0].title));
            expect(output.indexOf(" token\n—")==-1);
            System.out.println(output);
            System.out.println("PASS: isolated style comparison, stop and nonempty answers");
            e.releaseLora();
            StringBuilder zero=new StringBuilder();
            expect(OutputLora.compare(e,b,OutputLora.styles(0),"Ciao!",()->false,x->{},x->{},zero));
            expect(!e.hasLora() && zero.indexOf("Libera · LoRA IT · 0,00")>=0
                    && zero.indexOf("Scena · LoRA IT · 0,00")>=0);
            System.out.println("PASS: paired zero-strength test without loaded adapter");
        }
    }
}
