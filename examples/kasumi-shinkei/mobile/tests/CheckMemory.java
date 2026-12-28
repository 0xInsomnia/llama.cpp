package it.kasumi.shinkei;

// Replay a slow interval with and without a drop in mapped model RSS.
public final class CheckMemory {
    static void expect(boolean ok) { if (!ok) throw new AssertionError(); }
    static long[] sample(int i,int mib) {
        return new long[]{10000L*i,100L*i,-1,0,0,mib<0 ? -1 : 1024L*mib,0,0,20000000L*i,140000000,12000000,0,0,700000};
    }
    static void replay(int level,int headroom,boolean background,boolean adaptive,
                       int end,int expected) {
        int[] reads={0},events={0},hits={0},quick={0};
        MemoryTrace trace=new MemoryTrace(sample(0,3229),()->{
            reads[0]++;
            return sample(2,end);
        },()->{ int q=++quick[0]; long[] t=sample(q==1 ? 1 : 2,-1); if (q==8) t[11]=10000; return t; },()->level,()->headroom,()->{hits[0]++; return 54000;},
          ()->events[0],32,adaptive);
        for (int i=1;i<=32;i++) {
            if (background && i==4) events[0]++;
            trace.token();
        }
        String report=trace.finish(end<0 ? -1 : end*1024L);
        expect(reads[0]==(adaptive ? 1 : 0) && quick[0]==32 && hits[0]==expected);
        expect(report.contains("T32 ·") && report.contains("fault 10000/100"));
        if (adaptive && end==2080) expect(report.contains("1149 MiB a T8"));
        if (end<0) expect(report.contains("n.d."));
    }

    static void stable(int count) {
        int[] reads={0};
        MemoryTrace trace=new MemoryTrace(sample(0,3229),
            ()->{reads[0]++; return sample(1,3229);},()->sample(1,-1),()->0,()->2048,
            ()->{throw new AssertionError("Unexpected hint");},()->0,count,true);
        for (int i=1;i<=count;i++) trace.token();
        String report=trace.finish(3229*1024L-4);
        expect(reads[0]==0 && !report.contains("Calo massimo"));
        expect(report.contains("P95") && report.contains("T"+count+" ·"));
        expect(report.contains("Primi / ultimi")== (count==128));
    }

    public static void main(String[] args) {
        stable(32);
        stable(128);
        long[] t=sample(1,-1);
        t[9]=2000000000L; t[10]=80000000L; t[11]=44000; t[12]=70;
        String split=MemoryTrace.phaseReport(2090000000L,t);
        expect(split.contains("2000,0 ms") && split.contains("44000/70") && split.contains("altro 10,0 ms"));
        replay(1,2700,false,true,2080,1);
        replay(0,768,false,true,3101,1);
        replay(0,2048,false,true,3102,0);
        replay(0,767,false,true,2080,0);
        replay(2,2700,false,true,2080,0);
        replay(-1,2700,false,true,2080,0);
        replay(0,2700,true,true,2080,0);
        replay(0,2700,false,false,2080,0);
        replay(0,2700,false,true,-1,0);
        expect(SpikeReport.allowFull(1,1536,false,false));
        expect(!SpikeReport.allowFull(1,1535,false,false));
        expect(!SpikeReport.allowFull(2,2500,false,false));
        expect(!SpikeReport.allowFull(-1,2500,false,false));
        expect(!SpikeReport.allowFull(0,2500,true,false));
        expect(!SpikeReport.allowFull(0,2500,false,true));
        expect(SpikeReport.format(null).contains("non disponibile"));
        expect(SpikeReport.format(new double[]{1,2,3,4,5,6,7,8,9,2,1,1,1,4,371,5,7}).contains("50,0% in meno"));
        expect(SpikeReport.format(new double[]{1,2,3,4,5,6,7,8,9,1,2,1,1,4,371,5,7}).contains("100,0% in più"));
        System.out.println("PASS: light trace, pressure replay, upper bound, thermal & lifecycle guards");
    }
}
