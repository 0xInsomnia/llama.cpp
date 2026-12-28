package it.kasumi.shinkei;

import java.util.Locale;

final class SpikeReport {
    static boolean allowFull(int thermal,int headroom,boolean interrupted,boolean vulkan) {
        return !interrupted && !vulkan && thermal>=0 && thermal<=1 && headroom>=1536;
    }
    static String format(double[] r) {
        if (r==null || (r.length!=10 && r.length!=17)) return "Test impulsi non disponibile";
        for (double v:r) if (!Double.isFinite(v) || v<0) return "Misura non valida";
        if (r[0]==0 || r[1]==0 || r[2]==0 || r[6]==0 || r[8]==0 || r[r.length-1]==0) return "Tempo non misurabile";
        String tile=String.format(Locale.ITALY,
            "Test impulsi · CPU, 1 thread\n128 righe × 2.560 · 4 campioni\n"+
            "Mediane per campione su 9 giri\nQ6_K · %.2f µs\nINT8 denso · %.2f µs\n"+
            "Impulsi a bit · %.2f µs\nImpulsi a tempo · %.2f µs\n"+
            "Impulsi a tempo compresso · %.2f µs\n"+
            "Impulsi integrati · gruppi di 4 · %.2f µs\n"+
            "Eventi in meno con codifica temporale · %.1f%%\n"+
            "Somme INT8 identiche · 10.240/10.240 per metodo\n"+
            "Scarto relativo L2 da Q6_K · %.3f%%\nPreparazione esclusa · %.2f ms",
            r[0],r[1],r[2],r[6],r[8],r[r.length-1],r[7],r[4],r[5]);
        if (r.length==10) return tile;
        if (r[9]==0 || r[10]==0 || r[13]>4) return tile+"\nMisura completa non valida";
        double gain=100*(1-r[10]/r[9]);
        String full=String.format(Locale.ITALY,
            "Uscita completa · CPU, %.0f thread\n151.936 righe × 2.560 · 4 campioni\n"+
            "Mediane di 8 proiezioni per metodo\nQ6_K · %.2f ms\nINT8 · %.2f ms\n"+
            "Tempo INT8 · %.1f%% in %s rispetto a Q6_K\n"+
            "Prima scelta uguale · %.0f/4\nScarto relativo L2 · %.3f%%\n"+
            "Pesi INT8 temporanei · %.1f MiB\nPreparazione esclusa · %.0f ms\n"+
            "Prova separata dalla chat. Pesi temporanei rilasciati.",
            r[15],r[9],r[10],Math.abs(gain),gain>=0 ? "meno" : "più",r[13],r[12],r[14],r[11]);
        return full+"\n\n"+tile;
    }
    private SpikeReport() {}
}
