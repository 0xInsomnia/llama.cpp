package it.kasumi.shinkei;

import java.util.Locale;

final class Timing {
    private final long start=System.nanoTime();
    private long first,last;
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

    String summary() {
        return count+" token · "+rate()+" · "+seconds(System.nanoTime()-start)
            +"\nPrimo token "+(count==0 ? "—" : seconds(first-start));
    }
}
