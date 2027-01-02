package it.kasumi.shinkei;

import static java.nio.charset.StandardCharsets.UTF_8;
public final class CheckRecentTurns {
    static void require(boolean valid){if(!valid)throw new AssertionError();}
    public static void main(String[] args){
        RecentTurns turns=new RecentTurns();
        turns.add("invalid","  \n ");
        require(turns.column(0).length==0);
        turns.add("caffè\0?","sì\n☕");
        byte[] frozen=turns.column(1);
        require(new String(turns.column(0),UTF_8).equals("caffè ?"));
        require(new String(frozen,UTF_8).equals("sì\n☕"));
        for(int i=1;i<=128;i++){
            turns.add("Q"+i,"A"+i);
            String[] qs=new String(turns.column(0),UTF_8).split("\0");
            String[] as=new String(turns.column(1),UTF_8).split("\0");
            require(qs.length==Math.min(i+1,16) && as.length==qs.length);
            require(qs[qs.length-1].equals("Q"+i) && as[as.length-1].equals("A"+i));
            if(i>=16)require(qs[0].equals("Q"+(i-15)));
        }
        require(new String(frozen,UTF_8).equals("sì\n☕"));
        require(turns.display("now").contains("Q128") && !turns.display("now").contains("Q112"));
        turns.clear();
        require(turns.column(0).length==0 && turns.column(1).length==0);
        System.out.println("PASS history rotation, reset, UTF-8 and aligned fields");
    }
}
