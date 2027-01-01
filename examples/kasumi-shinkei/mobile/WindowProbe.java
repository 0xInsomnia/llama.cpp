package it.kasumi.shinkei;

import java.util.Arrays;
import java.util.Locale;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.function.IntSupplier;

/** Matched synthetic runs of the production B, C and D attention paths. */
final class WindowProbe {
    interface Sample { long[] run(int capacity,int start,int order); }
    private static final int[][] CASES={
        {128,16},{512,16},{128,64},{512,120},{128,90},{512,155},
        {128,120},{512,280},{128,155},{512,378},{128,500},{512,500}
    };
    private static final int ROUNDS=6, STEPS=12, MIN_CLEAN=4;
    private static String fmt(String f,Object... args) { return String.format(Locale.ITALY,f,args); }
    private static double median(double[] values,int count) {
        if (count<1) throw new IllegalArgumentException();
        double[] a=Arrays.copyOf(values,count);
        Arrays.sort(a);
        return (a[(count-1)/2]+a[count/2])/2;
    }
    private static void guard(BooleanSupplier stop,IntSupplier memory,int level) {
        if (stop.getAsBoolean()) throw new IllegalStateException("Test interrotto");
        if (memory.getAsInt()<768) throw new PressureGuard.Pause("Margine RAM insufficiente");
        if (level>=2) throw new PressureGuard.Pause("Stato termico elevato");
    }
    private static String change(String name,double[] values,int n) {
        return name+(n==0 ? " · n.d." : fmt(" · %+.1f%% (%d casi)",median(values,n),n));
    }
    private static String group(String name,double[] values,int n,int wins,int pairs) {
        return change(name,values,n)+(pairs==0 ? "" : fmt(" · D più rapida in %d/%d",wins,pairs));
    }
    static LayerTest.Result run(Sample sample,BooleanSupplier stop,Consumer<String> progress,
            IntSupplier thermal,IntSupplier memory,Consumer<String> checkpoint) {
        StringBuilder report=new StringBuilder("Shinkei Lab 0.27 · Cache leggera · CPU 5 thread\n"+
            "Solo attenzione · dati sintetici · nessun GGUF\n"+
            "B · diretta    C · 0.25    D · 0.26 adattiva\n"+
            "Mediane in µs per posizione. Scarti calcolati sulle coppie rispetto a C.\n"+
            "6 ordini × 12 posizioni per caso. Riscaldamento escluso.\n"+
            "Escludo le terne con fault, dati mancanti o stato termico variabile. Minimo 4 terne per caso.");
        int n=CASES.length,checked=0,usable=0,missing=0,hot=0,paged=0;
        int level=thermal.getAsInt(),nFull=0,nPrefix=0,nCross=0;
        double[] full=new double[n],prefix=new double[n],cross=new double[n],baseline=new double[n];
        int fullWins=0,fullPairs=0,controlWins=0,controlPairs=0,crossWins=0,crossPairs=0;
        long bytes=0;
        for (int[] config:CASES) {
            int cap=config[0],start=config[1],direct=-1;
            progress.accept("Cache leggera · "+(checked+1)+"/"+n+" · "+cap+" posizioni");
            double[][] time=new double[3][ROUNDS];
            double[] b=new double[ROUNDS],d=new double[ROUNDS];
            int clean=0,faster=0,excluded=0;
            long faults=0;
            for (int order=0;order<ROUNDS;order++) {
                int before=thermal.getAsInt();
                guard(stop,memory,before);
                long[] r=sample.run(cap,start,order);
                int after=thermal.getAsInt();
                guard(stop,memory,after);
                if (r==null || r.length!=8 || r[6]<=0 || r[7]<0 || r[7]>STEPS ||
                        (order>0 && direct!=r[7])) throw new IllegalStateException("Misura incompleta");
                bytes=Math.max(bytes,r[6]);
                direct=(int)r[7];
                boolean unknown=before<0 || after<0 || level<0,pressure=false;
                for (int i=0;i<3;i++) {
                    if (r[i]<=0) throw new IllegalStateException("Tempo non valido");
                    if (r[i+3]<0) unknown=true;
                    else if (r[i+3]>0) { pressure=true; faults+=r[i+3]; }
                }
                boolean changed=!unknown && (before!=level || after!=level);
                if (unknown) { missing++; excluded++; }
                if (changed) hot++;
                if (pressure) paged++;
                if (unknown || changed || pressure) continue;
                for (int i=0;i<3;i++) time[i][clean]=r[i]/(STEPS*1000.0);
                b[clean]=100.0*r[0]/r[1]-100;
                d[clean]=100.0*r[2]/r[1]-100;
                if (r[2]<r[1]) faster++;
                clean++;
            }
            String route=direct==0 ? "C" : direct==STEPS ? "B" : "C → B";
            report.append(fmt("\n\nCache %d · posizioni %d–%d · D usa %s\n"+
                "Terne valide %d/6 · fault noti %d · letture incomplete %d",
                cap,start,start+STEPS-1,route,clean,faults,excluded));
            usable+=clean;
            if (clean>=MIN_CLEAN) {
                double delta=median(d,clean);
                if (direct==STEPS) {
                    baseline[nFull]=median(b,clean);
                    full[nFull++]=delta;
                    fullWins+=faster;
                    fullPairs+=clean;
                } else if (direct==0) {
                    prefix[nPrefix++]=delta;
                    controlWins+=faster;
                    controlPairs+=clean;
                } else {
                    cross[nCross++]=delta;
                    crossWins+=faster;
                    crossPairs+=clean;
                }
                report.append(fmt("\nB %.1f (%+.1f%%) · C %.1f · D %.1f (%+.1f%%)\nD più rapida di C in %d/%d",
                    median(time[0],clean),median(b,clean),median(time[1],clean),median(time[2],clean),delta,faster,clean));
            } else report.append("\nDati insufficienti. Tempi esclusi.");
            checked++;
            checkpoint.accept(report.toString());
        }
        String counts=fmt("Terne valide %d/%d · casi utilizzabili %d/%d",usable,n*ROUNDS,nFull+nPrefix+nCross,n);
        String brief="Cache leggera · 0.27 · uscite identiche bit per bit\n"+counts+"\n"+
            (nFull+nPrefix+nCross==0 ? "Confronto incerto. Nessuna stima." :
            "Scarti rispetto a C · mediana per caso\n"+
            group("D usa B",full,nFull,fullWins,fullPairs)+"\n"+
            change("B diretta negli stessi casi",baseline,nFull)+"\n"+
            group("Cambio C → B",cross,nCross,crossWins,crossPairs)+"\n"+
            group("Controllo · D usa C",prefix,nPrefix,controlWins,controlPairs)+
            "\nNel controllo il calcolo è uguale. Lo scarto include la variabilità della misura.")+
            "\nSolo attenzione. La velocità della chat dipende anche dai pesi.";
        report.append(fmt("\n\nBuffer conteggiati · fino a %.1f MiB · thread esclusi\n"+
            "Termico iniziale %d · terne con variazioni %d · con fault %d · incomplete %d\n\n%s",
            bytes/1048576.0,level,hot,paged,missing,brief));
        return new LayerTest.Result(brief,report.toString());
    }
    private WindowProbe() {}
}
