package it.kasumi.shinkei;

import java.util.Arrays;
import java.util.Locale;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.function.IntSupplier;

/** Test the production attention graphs independently of the checkpoint. */
final class WindowProbe {
    interface Sample { long[] run(int capacity,int start,int order); }
    private static final int[] POSITIONS={16,120,155,500};
    private static final int ROUNDS=6, STEPS=12;
    private static String fmt(String f,Object... args) { return String.format(Locale.ITALY,f,args); }
    private static double median(double[] values) {
        double[] a=values.clone();
        Arrays.sort(a);
        return (a[(a.length-1)/2]+a[a.length/2])/2;
    }
    private static void guard(BooleanSupplier stop,IntSupplier memory,IntSupplier thermal) {
        if (stop.getAsBoolean()) throw new IllegalStateException("Test interrotto");
        if (memory.getAsInt()<768) throw new PressureGuard.Pause("Margine RAM insufficiente");
        if (thermal.getAsInt()>=2) throw new PressureGuard.Pause("Stato termico elevato");
    }
    static LayerTest.Result run(Sample sample,BooleanSupplier stop,Consumer<String> progress,
            IntSupplier thermal,IntSupplier memory,Consumer<String> checkpoint) {
        StringBuilder report=new StringBuilder("Shinkei Lab 0.25 · Cache leggera · CPU 5 thread\n"+
            "Solo attenzione · dati sintetici · nessun GGUF\n"+
            "A · 0.23   B · scrittura diretta   C · 0.24 e 0.25\n"+
            "Mediane in µs per posizione. Variazioni sui tempi delle coppie rispetto ad A.\n"+
            "6 ordini × 12 posizioni per caso. Riscaldamento escluso.");
        double[] direct=new double[8],prefix=new double[8];
        int level=thermal.getAsInt(),finished=0,win=0,pairs=0;
        long bytes=0,faults=0;
        boolean stable=level>=0,known=true;
        for (int start:POSITIONS) for (int cap:new int[]{128,512}) {
            progress.accept("Cache leggera · "+(finished+1)+"/8 · "+cap+" posizioni");
            double[][] time=new double[3][ROUNDS];
            double[] b=new double[ROUNDS],c=new double[ROUNDS];
            int faster=0;
            long local=0;
            boolean measured=true;
            for (int order=0;order<ROUNDS;order++) {
                guard(stop,memory,thermal);
                int before=thermal.getAsInt();
                long[] r=sample.run(cap,start,order);
                int after=thermal.getAsInt();
                guard(stop,memory,thermal);
                if (before!=level || after!=level) stable=false;
                if (r==null || r.length!=7 || r[6]<=0) throw new IllegalStateException("Misura incompleta");
                bytes=Math.max(bytes,r[6]);
                for (int i=0;i<3;i++) {
                    if (r[i]<=0) throw new IllegalStateException("Tempo non valido");
                    time[i][order]=r[i]/(STEPS*1000.0);
                    if (r[i+3]<0) known=measured=false;
                    else local+=r[i+3];
                }
                b[order]=100.0*r[1]/r[0]-100;
                c[order]=100.0*r[2]/r[0]-100;
                if (r[2]<r[0]) faster++;
            }
            faults+=local;
            pairs+=faster;
            direct[finished]=median(b);
            prefix[finished]=median(c);
            if (prefix[finished]<0) win++;
            report.append(fmt("\n\nCache %d · posizioni %d–%d\nA %.1f · B %.1f (%+.1f%%) · C %.1f (%+.1f%%)\n"+
                "C più rapida di A in %d/6 · fault maggiori %s",cap,start,start+STEPS-1,
                median(time[0]),median(time[1]),direct[finished],median(time[2]),prefix[finished],
                faster, measured ? Long.toString(local) : "n.d."));
            finished++;
            checkpoint.accept(report.toString());
        }
        String advice=!stable || !known || faults>0 ?
            "Letture termiche variabili, fault o dati mancanti. Confronto incerto." :
            "Misura isolata. La velocità della chat dipende anche dai pesi.";
        String brief=fmt("Cache leggera · 8/8 casi · uscite identiche bit per bit\n"+
            "Tempo mediano relativo ad A · B %+.1f%% · C %+.1f%%\nC più rapida di A in %d/8 casi e %d/48 coppie.\n%s",
            median(direct),median(prefix),win,pairs,advice);
        report.append(fmt("\n\nBuffer conteggiati · fino a %.1f MiB · thread esclusi\n"+
            "Stato termico iniziale %d · stabile %s · fault maggiori %s\n\n%s",
            bytes/1048576.0,level,stable ? "sì" : "no",known ? Long.toString(faults) : "n.d.",brief));
        return new LayerTest.Result(brief,report.toString());
    }
    private WindowProbe() {}
}
