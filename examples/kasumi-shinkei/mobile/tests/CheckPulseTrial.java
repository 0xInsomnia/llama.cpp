package it.kasumi.shinkei;

final class CheckPulseTrial {
    private static void require(boolean good){if(!good)throw new AssertionError();}
    static long[] row(boolean events,long us,long faults){
        return new long[]{12345,us,faults,32,events?600000:0,events?15:0,events?31:32,events?24:0,events?2000000:0,faults};
    }
    static String result(long a,long b,long faults,int level){
        PulseTrial p=new PulseTrial();
        p.add(row(false,10000000,0),0,0);
        p.add(row(true,a,faults),0,level);
        p.add(row(true,b,0),0,0);
        p.add(row(false,10000000,0),0,0);
        return p.report();
    }
    public static void main(String[] args){
        String win=result(8000000,9000000,0,0);
        require(win.contains("-15,0%") && win.contains("Impulsi più rapidi"));
        require(result(12000000,11000000,0,0).contains("Denso più rapido"));
        require(result(8000000,11000000,0,0).contains("variabile"));
        require(result(8000000,9000000,1,0).contains("incerto"));
        require(result(8000000,9000000,0,-1).contains("incerto"));
        require(result(8000000,9000000,0,1).contains("incerto"));
        for(int fault=0;fault<2;fault++){
            PulseTrial cost=new PulseTrial();
            for(int i=0;i<4;i++){
                boolean events=i==1 || i==2;
                long[] r=row(events,events?8000000:10000000,0);
                r[0]=events?4000000:1000000;
                r[9]=fault;
                cost.add(r,0,0);
            }
            String text=cost.report();
            require(text.contains("-20,0%") && text.contains(fault==0?"+9,1%":"avvio incerto"));
        }
        PulseTrial test=new PulseTrial();
        require(test.report().contains("parziale"));
        test.add(row(false,10000000,0),0,0);
        test.add(row(true,8000000,0),0,0);
        long[] bad=row(true,8000000,0);
        bad[6]=29;
        try{test.add(bad,0,0);throw new AssertionError();}catch(IllegalStateException expected){}
        bad=row(true,8000000,0);bad[8]++;
        try{test.add(bad,0,0);throw new AssertionError();}catch(IllegalStateException expected){}
        bad=row(true,8000000,0);bad[7]=0;
        try{test.add(bad,0,0);throw new AssertionError();}catch(IllegalStateException expected){}
        require(win.contains("24/32 passi") && win.contains("25,17%"));
        System.out.println("PASS paired durations, order effects, faults, thermal readings, partial and divergent tests");
    }
}
