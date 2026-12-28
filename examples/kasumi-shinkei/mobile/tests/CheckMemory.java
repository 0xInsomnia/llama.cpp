package it.kasumi.shinkei;

// Replay the 0.4 drop, then simulate low memory, thermal changes and missing data.
public final class CheckMemory {
    static void expect(boolean ok) { if (!ok) throw new AssertionError(); }
    static long[] sample(int i,int mib) {
        return new long[]{1000L*i,0,-1,0,0,mib<0 ? -1 : 1024L*mib,0,0};
    }
    static void replay(int level,int headroom,boolean background,boolean adaptive,
                       int end,int expected) {
        int[] calls={0},events={0},hits={0};
        MemoryTrace trace=new MemoryTrace(sample(0,3229),()->{
            int n=++calls[0];
            return sample(n,n==1 ? 3229 : end);
        },()->level,()->headroom,()->{hits[0]++; return 54000;},()->events[0],true,adaptive);
        for (int i=1;i<=32;i++) {
            if (background && i==4) events[0]++;
            trace.token();
        }
        String report=trace.finish();
        expect(calls[0]==5 && hits[0]==expected);
        expect(report.contains("T32 ·") && report.contains("fault 1000"));
        if (end==2080) expect(report.contains("1149 MiB a T8"));
        if (end<0) expect(report.contains("n.d."));
    }
    public static void main(String[] args) {
        replay(1,2700,false,true,2080,1);
        replay(0,768,false,true,3101,1);
        replay(0,2048,false,true,3102,0);
        replay(0,767,false,true,2080,0);
        replay(2,2700,false,true,2080,0);
        replay(-1,2700,false,true,2080,0);
        replay(0,2700,true,true,2080,0);
        replay(0,2700,false,false,2080,0);
        replay(0,2700,false,true,-1,0);
        expect(SpikeReport.format(null).contains("non disponibile"));
        expect(SpikeReport.format(new double[]{1,2,3,4,5,6}).contains("3,00×"));
        expect(SpikeReport.format(new double[]{2,2,1,4,5,6}).contains("50,0%"));
        System.out.println("PASS: pressure replay, upper bound, thermal & lifecycle guards, missing counters");
    }
}
