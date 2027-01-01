package it.kasumi.shinkei;

import java.util.Locale;
import java.util.function.IntSupplier;

/** One inference or one trial. Poll only at safe token boundaries. */
final class RunStats {
    private final Engine engine;
    private final Policy policy;
    private final IntSupplier thermal;
    private final long[] before;
    private final StringBuilder trace=new StringBuilder();
    private int active,intervals,nextPoll=8,changes;
    private long anchor,last;
    private final boolean auto;
    private MemoryTrace memory;

    void monitor(IntSupplier headroom,IntSupplier events,boolean detailed,boolean adaptive) {
        monitor(headroom,events,detailed ? 32 : 0,adaptive);
    }

    void monitor(IntSupplier headroom,IntSupplier events,int limit,boolean adaptive) {
        memory=new MemoryTrace(before,engine::counters,engine::fastCounters,thermal,headroom,engine::hint,events,limit,adaptive);
    }

    RunStats(Engine engine,Policy policy,int mode,IntSupplier thermal) {
        this.engine=engine; this.policy=policy; this.thermal=thermal;
        auto=mode==Policy.AUTO;
        active=auto ? policy.choose(thermal.getAsInt(),0) : mode;
        trace.append(active);
        engine.useThreads(active);
        before=engine.counters();
    }

    String active() { return active+" thread"; }

    void step(int id,int position) {
        if (memory!=null && id>=0) memory.token();
        if (!auto) return;
        if (id<0) {
            if (position>=nextPoll) {
                nextPoll=position+8;
                decide(0);
            }
            return;
        }
        long now=System.nanoTime(); last=now;
        if (anchor==0) { anchor=now; return; }
        if (++intervals>=8) evaluate(now);
    }

    private void evaluate(long now) {
        double rate=intervals*1e9/Math.max(1L,now-anchor);
        anchor=now; intervals=0;
        decide(rate);
    }

    private void decide(double speed) {
        int next=policy.choose(thermal.getAsInt(),speed);
        if (next==active) return;
        engine.useThreads(next);
        active=next;
        if (++changes<=6) trace.append(" → ").append(next);
        else if (changes==7) trace.append(" …");
    }

    private static String delta(long a,long b) {
        return a<0 || b<a ? "n.d." : Long.toString(b-a);
    }

    private static String mib(long kib) { return kib<0 ? "n.d." : (kib/1024)+" MiB"; }

    String finish() {
        long[] end=engine.counters();
        String reads=before[2]<0 || end[2]<before[2] ? "n.d." :
            String.format(Locale.ITALY,"%.1f MiB",(end[2]-before[2])/1048576.0);
        String rss=before[5]<0 || end[5]<0 ? "n.d." :
            (before[5]/1024)+" → "+(end[5]/1024)+" MiB";
        String gpu=end[4]>0 ? " · "+end[4]+"/"+end[3]+" proiezioni GPU" : "";
        String cpu=before[7]<0 || end[7]<before[7] ? "n.d." :
            Timing.seconds((end[7]-before[7])*1000L);
        String report="Thread "+trace+" · "+engine.backend()+gpu+
            "\n"+engine.placement()+" · Tempo CPU "+cpu+
            "\nLettura a blocchi · "+end[6]+" token"+
            (engine.wide() ? " · "+end[16]+"×8 + "+((end[6]-8*end[16]-2*end[17])/4)+"×4 + "+end[17]+"×2" : "")+
            (engine.cached() || engine.q4() ? "\nPesi in RAM · "+rss+
                "\nGGUF / "+(engine.q4() ? "Q4" : "INT8")+" finali · "+mib(end[14])+" / "+mib(end[15]) :
                "\nGGUF in RAM · "+rss)+"\nLetture app "+reads+
            " · Fault maggiori "+delta(before[0],end[0]);
        if (engine.q4()) {
            report+="\nQ4 · 99 matrici · 406,3 MiB in meno di pesi per token rispetto ad A";
            if (engine.pulseProfile()==6 && end[21]>0) report+=String.format(Locale.ITALY,
                    "\nImpulsi da T2 · %d passaggi su 36 livelli"+
                    "\nRighe FFN up saltate · %.1f%% (%d su %d)"+
                    "\nPesi evitati rispetto a F · %.1f MiB per passaggio"+
                    "\nStima dai pesi, esclusi RAM temporanea e accessi alla cache.",
                    end[18],100.0*end[19]/end[21],end[19],end[21],1440.0*end[19]/end[18]/1048576);
        } else if (engine.pulseProfile()!=0) {
            report+="\nFFN da T2 · "+end[18]+" passaggi per livello";
            if (end[21]>0) report+=String.format(Locale.ITALY,
                    "\nGruppi saltati · L3 %.1f%% · L4 %.1f%% (su %d per livello)",
                    100.0*end[19]/end[21],100.0*end[20]/end[21],end[21]);
        }
        // Short answers contribute a sample only for the next turn.
        if (auto && intervals>=5) policy.choose(thermal.getAsInt(),intervals*1e9/Math.max(1L,last-anchor));
        if (end[3]>0) report+=String.format(Locale.ITALY,
                "\nUscita e scelta · %.1f ms/token · %.2f s totali",end[8]/1e6/end[3],end[8]/1e9);
        return report+(memory==null ? "" : memory.finish(end[5]));
    }
}
