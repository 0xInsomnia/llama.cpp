package it.kasumi.shinkei;
import static java.nio.charset.StandardCharsets.UTF_8;
class Vision {
    private static native void cancel(boolean value);
    private static native void release();
    private native long[] measure(byte[] home,int phase);
    private native byte[] generate(byte[] dir,byte[] question,byte[] previous,byte[] last,byte[] rgb,int w,int h,boolean events,int limit,byte[] system);
    String response="";
    int ticks;
    void tick(long faults){ticks++;}
    void stream(byte[] bytes,long faults){response=new String(bytes,UTF_8);}
    private void profileTests(String dir)throws Exception{
        String base=new String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(dir,"kasumi-it.txt")),UTF_8);
        String scene=new String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(dir,"scena-it.txt")),UTF_8);
        PromptProfile p=new PromptProfile(base,scene,null);
        byte[] home="jit".getBytes(UTF_8);
        String[] cases={
            "Scrivi solo 5.",
            "Da una barra di 120 mm ricavo pezzi da 30 mm senza scarto. Quanti? Solo la cifra.",
            "Se dico che oggi sono al verde, mi mancano soldi o vestiti? Una parola.",
            "Che macchna da paura! È un complimento o una minaccia? Una parola.",
            "Siamo in scena. Tu sei Lea, io sono Teo. Chi ha la chiave? Scrivi solo il nome.",
            "Teo ti passa la chiave. Chi ce l’ha adesso? Scrivi solo il nome.",
            "Fuori scena. Quanto fa 8 per 7? Solo il numero.",
            "Criticare la censura di un libro significa per forza approvarne le idee? Solo sì o no.",
            "In gergo italiano che cosa indica il termine pompino? Un sinonimo clinico, una parola."};
        for(boolean events:new boolean[]{false,true}){
            p.newChat();
            RecentTurns turns=new RecentTurns();
            for(int i=0;i<cases.length;i++){
                if(i==4){
                    p.apply(p.base(),true,"Teo ha la chiave. Lea tiene una torcia. Sono colleghi.");
                    turns.clear();
                }
                response="";
                String q=cases[i];
                String summary=new String(generate(home,q.getBytes(UTF_8),turns.column(0),turns.column(1),
                    null,0,0,events,12,p.bytes()),UTF_8);
                System.out.println((events?"E":"D")+"\t"+i+"\t"+response.replace('\n',' ').replace('\t',' ')+"\t"+summary.split(" · ")[0]);
                turns.add(q,response);
            }
            release();
        }
    }
    public static void main(String[] args)throws Exception {
        if(System.getenv("PROFILE_DIR")!=null){new Vision().profileTests(System.getenv("PROFILE_DIR"));return;}
        Vision v=new Vision();
        byte[] base="jit".getBytes(UTF_8);
        PulseTrial trial=new PulseTrial();
        try {v.measure(base,2);throw new AssertionError();}
        catch(IllegalStateException expected){System.out.println(expected.getMessage());}
        for(int i=0;i<5;i++){
            long[] row=v.measure(base,i);
            System.out.println("phase "+i+" "+java.util.Arrays.toString(row));
            if(i>0)trial.add(row,0,0); // Simulated thermal readings on Linux.
        }
        if(v.ticks!=6+4*32)throw new AssertionError();
        System.out.println(trial.report());
        release();
        RecentTurns turns=new RecentTurns();
        for(String q:new String[]{"Il codice è 73. Rispondi solo OK.","Qual era il codice? Solo le cifre."}){
            v.response="";
            String status=new String(v.generate(base,q.getBytes(UTF_8),turns.column(0),turns.column(1),null,0,0,true,768,null),UTF_8);
            System.out.println(v.response+" "+status);
            if(!v.response.trim().equals(q.startsWith("Il codice")?"OK":"73"))throw new AssertionError();
            turns.add(q,v.response);
        }
        release();release();
    }
}
