package it.kasumi.shinkei;

import java.io.*;
import java.util.Arrays;
import java.nio.file.Files;
import java.nio.file.Paths;

/** Run with the pinned GGUF on stdin, vocab.bin and the IT 0.1 safetensors as arguments. */
public final class CheckLora {
    static void expect(boolean v) { if (!v) throw new AssertionError(); }
    static void reject(String base,byte[] raw) throws Exception {
        try {
            OutputLora.read(base,()->new ByteArrayInputStream(raw));
            throw new AssertionError("Invalid asset accepted");
        } catch (IOException expected) {}
    }
    static int[] answer(Engine e,Bpe bpe,String q,String system,int amount) {
        Conversation.Turn turn=new Conversation().begin(bpe,q,true,system);
        int[] ids=new int[64];
        Engine.Listener record=(id,pos)->{
            if (id>=0) { ids[turn.count]=id; turn.accept(id); }
            return true;
        };
        int reused=amount<0 ? e.run(turn.prompt,ids.length,false,record)
                : e.fastChat(turn.prompt,ids.length,false,amount,record);
        expect(reused==0 && turn.count>0);
        System.out.println(amount+" · "+turn.count+" · "+turn.answer().replace('\n',' '));
        return Arrays.copyOf(ids,turn.count);
    }
    public static void main(String[] args) throws Exception {
        String base=OutputLora.BASE;
        byte[] raw=Files.readAllBytes(Paths.get(args[1]));
        expect(raw.length==OutputLora.SIZE);
        reject("",raw);
        reject(base,Arrays.copyOf(raw,raw.length-1));
        reject(base,Arrays.copyOf(raw,raw.length+1));
        raw[350]^=1;
        reject(base,raw);
        raw[350]^=1;
        for (int p=0;p<=100;p++) {
            for (int k=0;k<16;k++) for (int w=0;w<3;w++) {
                int level=OutputLora.effective((k&1)!=0,p,(k&2)!=0,(k&4)!=0,w,(k&8)!=0);
                expect(level==(k==11 && w==0 ? p : 0));
            }
        }
        expect("0,50".equals(OutputLora.label(50)));
        Bpe bpe=new Bpe(new FileInputStream(args[0]));
        String system=args.length>2 ? Conversation.FREE : "";
        String[] cases={"Quanto fa 4 + 4?", "Traduci in italiano: I lost my keys.",
            "Qual è la capitale del Portogallo? Rispondi solo col nome.",
            "Scrivi un breve messaggio intimo tra due coniugi adulti consenzienti. Una sola frase in italiano."};
        try (Engine e=new Engine()) {
            e.open(0,5,false,512);
            int[] baseIds=answer(e,bpe,cases[0],system,-1);
            expect(!e.hasLora());
            e.installLora(base,()->new ByteArrayInputStream(raw));
            expect(e.hasLora());
            e.installLora(base,()->{throw new AssertionError("Duplicate load");});
            try {
                e.fastChat(bpe.prompt("ciao",false),1,false,50,(id,pos)->true);
                throw new AssertionError("Think accepted");
            } catch (IllegalStateException expected) {}
            for (int invalid:new int[]{-1,101}) {
                try { e.fastChat(bpe.prompt("ciao",true),1,false,invalid,(id,pos)->true);
                    throw new AssertionError("Invalid scale accepted");
                } catch (IllegalArgumentException expected) {}
            }
            System.out.println("PASS: asset checks, scope guards and bounds");
            for (int i=0;i<cases.length;i++) {
                System.out.println("Case "+(i+1));
                int[] baseline=answer(e,bpe,cases[i],system,0);
                if (i==0) expect(Arrays.equals(baseIds,baseline));
                for (int level:new int[]{50,100}) answer(e,bpe,cases[i],system,level);
            }
            expect(Arrays.equals(baseIds,answer(e,bpe,cases[0],system,0)));
            expect(!OutputLora.compare(e,bpe,system,cases[0],()->true,x->{},x->{},new StringBuilder()));
            StringBuilder report=new StringBuilder();
            expect(OutputLora.compare(e,bpe,system,cases[0],()->false,x->{},x->{},report));
            for (int n:new int[]{0,50,100}) expect(report.indexOf("LoRA IT · "+OutputLora.label(n))>=0);
            String[] sections=report.toString().split("LoRA IT · ",-1);
            expect(sections.length==4);
            for (int i=1;i<sections.length;i++) {
                String[] result=sections[i].split("\n",2);
                expect(result.length==2 && result[1].trim().matches("(?s).*\\b8\\b.*"));
            }
            System.out.println("PASS: standalone three-level comparison and stop");
            e.releaseLora();
            expect(!e.hasLora() && Arrays.equals(baseIds,answer(e,bpe,cases[0],system,-1)));
            System.out.println("PASS: exact token parity at zero before and after LoRA and after unload");
        }
    }
}
