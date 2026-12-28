package it.kasumi.shinkei;

import java.util.Arrays;
import java.util.Locale;
import java.util.function.IntSupplier;
import java.util.function.Supplier;

/** Only timing, process counters and model RSS. No prompts or IDs. */
final class MemoryTrace {
    private static final long KIB=1024L, DROP=128*KIB;
    private final Supplier<long[]> counters,fast;
    private final IntSupplier thermal,headroom,hint,interruptions;
    private final boolean detailed,adaptive;
    private final int initialInterruptions,limit,stride;
    private final StringBuilder rows=new StringBuilder();
    private final long[] gaps;
    private int count,prev,slowest,dropAt,scans;
    private long anchor,last,largest,peak,drop,major,minor,head,overhead;
    private boolean extra,attempted;
    private String action="";

    MemoryTrace(long[] before,Supplier<long[]> counters,Supplier<long[]> fast,IntSupplier thermal,
                IntSupplier headroom,IntSupplier hint,IntSupplier interruptions,
                int benchmarkTokens,boolean adaptive) {
        this.counters=counters;
        this.fast=fast;
        this.thermal=thermal;
        this.headroom=headroom;
        this.hint=hint;
        this.interruptions=interruptions;
        limit=benchmarkTokens;
        detailed=limit>0;
        gaps=new long[Math.max(0,limit-1)];
        stride=limit==32 ? 8 : 16;
        this.adaptive=adaptive;
        initialInterruptions=interruptions.getAsInt();
        major=before[0];
        minor=before[1];
        peak=before[5];
    }

    private static String rss(long kib) {
        if (kib<0) return "n.d.";
        if (kib>0 && kib<KIB) return "<1 MiB";
        return (kib/KIB)+" MiB";
    }

    private static String delta(long a,long b) {
        return a<0 || b<a ? "n.d." : Long.toString(b-a);
    }

    private void observe(long used,int at) {
        if (used<0) return;
        peak=Math.max(peak,used);
        if (peak-used>drop) { drop=peak-used; dropAt=at; }
    }

    void token() {
        long now=System.nanoTime();
        count++;
        long gap=last==0 ? 0 : now-last;
        if (count>1 && count<=limit) gaps[count-2]=gap;
        if (gap>largest) { largest=gap; slowest=count; }
        last=now;
        boolean stalled=gap>=450000000L;
        if (count!=1 && count%stride!=0 && (!stalled || extra)) return;
        // A cheap process snapshot for ordinary intervals. Do not walk the
        // full file mapping on every sample. Recheck it on the first stall
        // or surge in major faults. The final snapshot comes from RunStats.
        long[] snap=count==1 ? counters.get() : fast.get();
        boolean surge=major>=0 && snap[0]-major>=8192;
        boolean scan=count==1;
        if (count!=1 && count!=limit && !extra && (stalled || surge)) {
            snap=counters.get();
            scan=extra=true;
        }
        if (scan) scans++;
        long used=snap[5],faults=snap[0];
        int level=thermal.getAsInt();
        observe(used,count);
        if (used>=0 && peak-used>=DROP && adaptive && !attempted && count!=limit) {
            if (level>=0 && level<2 && interruptions.getAsInt()==initialInterruptions &&
                    headroom.getAsInt()>=768) {
                attempted=true;
                int kib=hint.getAsInt();
                action="\nAnticipo a T"+count+(kib>0 ? " · richiesti "+rss(kib) : " · non disponibile");
            } else action="\nAnticipo sospeso a T"+count+" · condizioni del sistema";
        }
        if (detailed) {
            rows.append("\nT").append(count);
            if (prev>0) rows.append(String.format(Locale.ITALY," · %.2f tok/s",
                (count-prev)*1e9/Math.max(1L,now-anchor)));
            if (scan) rows.append(" · ").append(rss(used));
            rows.append(" · fault ").append(delta(major,faults)).append("/").append(delta(minor,snap[1]));
            rows.append(String.format(Locale.ITALY," · uscita %.1f ms",(snap[8]-head)/1e6/(count-prev)));
            rows.append(" · term. ").append(level<0 ? "?" : Integer.toString(level));
        }
        major=faults;
        minor=snap[1];
        head=snap[8];
        prev=count;
        last=anchor=System.nanoTime();
        overhead+=last-now;
    }

    String finish(long endRss) {
        if (count==0) return "";
        observe(endRss,count);
        String gap=slowest>0 ? "\nIntervallo massimo "+Timing.seconds(largest)+" prima di T"+slowest : "";
        String status=interruptions.getAsInt()!=initialInterruptions ? "\nPausa app o avviso di memoria durante la prova" : "";
        String loss=drop>=KIB ? "\nCalo massimo GGUF osservato "+rss(drop)+" a T"+dropAt : "";
        String summary="";
        if (detailed && count>1 && count<=limit) {
            long[] sorted=Arrays.copyOf(gaps,count-1);
            Arrays.sort(sorted);
            long p95=sorted[(int)Math.ceil(sorted.length*0.95)-1];
            summary=String.format(Locale.ITALY,"\nIntervalli · mediana %.0f ms · P95 %.0f ms",
                    sorted[(sorted.length-1)/2]/1e6,p95/1e6);
            if (count>=64) {
                long first=0,tail=0;
                for (int i=0;i<31;i++) {
                    first+=gaps[i]; tail+=gaps[count-2-i];
                }
                summary+=String.format(Locale.ITALY,"\nPrimi / ultimi 32 · %.2f / %.2f tok/s",
                        31e9/Math.max(1L,first),31e9/Math.max(1L,tail));
            }
        }
        return rows.toString()+summary+gap+loss+action+status+
            (detailed ? "\nControlli e anticipo "+Timing.seconds(overhead)+" · scansioni interne "+scans : "");
    }
}
