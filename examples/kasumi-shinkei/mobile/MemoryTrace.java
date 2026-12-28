package it.kasumi.shinkei;

import java.util.Locale;
import java.util.function.IntSupplier;
import java.util.function.Supplier;

/** Token numbers, process counters and model RSS only. No prompts or IDs. */
final class MemoryTrace {
    private static final long KIB=1024L, DROP=128*KIB;
    private final Supplier<long[]> counters;
    private final IntSupplier thermal,headroom,hint,interruptions;
    private final boolean detailed,adaptive;
    private final int initialInterruptions;
    private final StringBuilder rows=new StringBuilder();
    private int count,prev,slowest,dropAt;
    private long anchor,last,largest,peak,drop,major,overhead;
    private boolean extra,attempted;
    private String action="";

    MemoryTrace(long[] before,Supplier<long[]> counters,IntSupplier thermal,
                IntSupplier headroom,IntSupplier hint,IntSupplier interruptions,
                boolean detailed,boolean adaptive) {
        this.counters=counters;
        this.thermal=thermal;
        this.headroom=headroom;
        this.hint=hint;
        this.interruptions=interruptions;
        this.detailed=detailed;
        this.adaptive=adaptive;
        initialInterruptions=interruptions.getAsInt();
        major=before[0];
        peak=before[5];
    }

    private static String rss(long kib) { return kib<0 ? "n.d." : (kib/KIB)+" MiB"; }

    void token() {
        long now=System.nanoTime();
        count++;
        long gap=last==0 ? 0 : now-last;
        if (gap>largest) { largest=gap; slowest=count; }
        last=now;
        if (count!=1 && count%(detailed ? 8 : 16)!=0) {
            // At most one extra snapshot at the first long stall.
            if (extra || gap<750000000L) return;
            extra=true;
        }
        long[] snap=counters.get();
        long used=snap[5],faults=snap[0];
        int level=thermal.getAsInt();
        int flags=interruptions.getAsInt();
        if (used>=0) {
            peak=Math.max(peak,used);
            if (peak-used>drop) { drop=peak-used; dropAt=count; }
            if (peak-used>=DROP && adaptive && !attempted && (!detailed || count<32)) {
                if (level>=0 && level<2 && flags==initialInterruptions && headroom.getAsInt()>=768) {
                    attempted=true;
                    int kib=hint.getAsInt();
                    action="\nAnticipo a T"+count+(kib>0 ? " · richiesti "+rss(kib) : " · non disponibile");
                } else action="\nAnticipo sospeso a T"+count+" · condizioni del sistema";
            }
        }
        if (detailed) {
            rows.append("\nT").append(count).append(" · ").append(rss(used));
            if (prev>0) rows.append(String.format(Locale.ITALY," · %.2f tok/s",
                (count-prev)*1e9/Math.max(1L,now-anchor)));
            rows.append(" · fault ").append(faults<major || major<0 ? "n.d." : Long.toString(faults-major));
            rows.append(" · term. ").append(level<0 ? "?" : Integer.toString(level));
        }
        major=faults;
        prev=count;
        last=anchor=System.nanoTime();
        overhead+=last-now;
    }

    String finish() {
        if (count==0) return "";
        String gap=slowest>0 ? "\nIntervallo massimo "+Timing.seconds(largest)+" prima di T"+slowest : "";
        String status=interruptions.getAsInt()!=initialInterruptions ? "\nPausa app o avviso di memoria durante la prova" : "";
        String loss=dropAt>0 ? "\nCalo massimo GGUF "+rss(drop)+" a T"+dropAt : "";
        return rows.toString()+gap+loss+action+status+
            (detailed ? "\nControlli e anticipo "+Timing.seconds(overhead) : "");
    }
}
