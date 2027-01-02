package it.kasumi.shinkei;
import static java.nio.charset.StandardCharsets.UTF_8;
class Vision {
    private static native void cancel(boolean value);
    private static native void release();
    private native long[] measure(byte[] home,int phase);
    private native byte[] generate(byte[] dir,byte[] question,byte[] previous,byte[] last,byte[] rgb,int w,int h,boolean events,int limit);
    String response="";
    int ticks;
    void tick(long faults){ticks++;}
    void stream(byte[] bytes,long faults){response=new String(bytes,UTF_8);}
    public static void main(String[] args) {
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
            String status=new String(v.generate(base,q.getBytes(UTF_8),turns.column(0),turns.column(1),null,0,0,true,768),UTF_8);
            System.out.println(v.response+" "+status);
            if(!v.response.trim().equals(q.startsWith("Il codice")?"OK":"73"))throw new AssertionError();
            turns.add(q,v.response);
        }
        release();release();
    }
}
