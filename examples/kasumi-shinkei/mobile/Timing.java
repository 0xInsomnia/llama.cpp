package it.kasumi.shinkei;

import java.util.Locale;

final class Timing {
    private final long start=System.nanoTime();
    private long first,last,elapsed;
    int count;

    void token() {
        last=System.nanoTime();
        if (count++==0) first=last;
    }

    static String seconds(long nanos) {
        return String.format(Locale.ITALY,"%.2f s",nanos/1e9);
    }

    String rate() {
        if (count<2 || last<=first) return "— tok/s";
        return String.format(Locale.ITALY,"%.2f tok/s",(count-1)*1e9/(last-first));
    }

    static long median(long a,long b,long c) {
        return Math.max(Math.min(a,b),Math.min(Math.max(a,b),c));
    }

    // Only complete equal-length runs are passed in. Each figure is the
    // median of its own series, so a slow first token cannot hide fast decode.
    static String medians(Timing a, Timing b, Timing c) {
        if (a.count<2 || a.count!=b.count || a.count!=c.count) return "";
        long first=median(a.first-a.start,b.first-b.start,c.first-c.start);
        long total=median(a.elapsed,b.elapsed,c.elapsed);
        long decode=median(a.last-a.first,b.last-b.first,c.last-c.first);
        return "Mediane · 3 prove da "+a.count+" token\nPrimo token "+seconds(first)
            +" · Totale "+seconds(total)+"\nGenerazione "
            +String.format(Locale.ITALY,"%.2f tok/s",(a.count-1)*1e9/Math.max(1L,decode));
    }

    long totalNanos() { return elapsed; }
    long decodeNanos() { return count>1 ? last-first : 0; }

    String summary() {
        if (elapsed==0) elapsed=System.nanoTime()-start;
        return count+" token · "+rate()+" · "+seconds(elapsed)
            +"\nPrimo token "+(count==0 ? "—" : seconds(first-start));
    }
}
