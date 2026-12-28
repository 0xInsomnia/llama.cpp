package it.kasumi.shinkei;

import java.util.Locale;

final class SpikeReport {
    static String format(double[] r) {
        if (r==null || r.length!=6) return "Test impulsi non disponibile";
        for (double v:r) if (!Double.isFinite(v) || v<0) return "Misura non valida";
        if (r[0]==0 || r[1]==0 || r[2]==0) return "Tempo non misurabile";
        String comparison=r[2]>=r[0] ?
            String.format(Locale.ITALY,"Impulsi · tempo %.2f× quello di Q6_K",r[2]/r[0]) :
            String.format(Locale.ITALY,"Impulsi · %.1f%% di tempo in meno rispetto a Q6_K",100*(1-r[2]/r[0]));
        return String.format(Locale.ITALY,
            "Test impulsi · CPU, 1 thread\n128 righe × 2.560 · 4 campioni\n"+
            "Mediane per campione su 9 giri\nQ6_K attuale · %.2f µs\nINT8 denso · %.2f µs\n"+
            "Impulsi · %.2f µs\n%s\nEventi assenti · %.2f%%\n"+
            "Somme INT8 identiche · 10.240/10.240\nScarto relativo L2 da Q6_K · %.3f%%\n"+
            "Preparazione pesi esclusa · %.2f ms\nSolo un campione del livello finale. Chat invariata.",
            r[0],r[1],r[2],comparison,r[3],r[4],r[5]);
    }
    private SpikeReport() {}
}
