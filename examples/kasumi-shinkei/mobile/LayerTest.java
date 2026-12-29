package it.kasumi.shinkei;

import java.util.Arrays;
import java.util.Locale;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.function.Supplier;

/** Runs only on the inference worker. No chat prompt, cache file or LoRA. */
final class LayerTest {
    private static final int LAYERS=36, TOKENS=32, THREADS=5;
    private static String fmt(String pattern,Object... args) {
        return String.format(Locale.ITALY,pattern,args);
    }
    static final class Battery {
        final long nWh,uAh;
        final int mV;
        final long uA;
        Battery(long energy,long charge,int voltage) { this(energy,charge,voltage,0); }
        Battery(long energy,long charge,int voltage,long microamps) {
            nWh=energy; uAh=charge; mV=voltage; uA=microamps;
        }
    }

    // Conservative lab sanity check for the whole phone during CPU load.
    // These are reporting limits, not calibrated device specifications.
    static boolean plausible(double milliJoules,double seconds) {
        double watts=milliJoules/1000.0/seconds;
        return seconds>0 && watts>=0.1 && watts<=30.0;
    }
    // Require two separate drops. 1 µAh times 1 mV = 1 nWh = 0.0036 mJ.
    static String energy(Battery a,Battery b,Battery c,double seconds) {
        if (a==null || b==null || c==null) return "n.d.";
        if (a.nWh>b.nWh && b.nWh>c.nWh && c.nWh>0) {
            double total=(a.nWh-c.nWh)*0.0036;
            if (plausible(total,seconds)) return fmt("%.0f mJ/token (energia)",total/TOKENS);
        }
        if (a.uAh>b.uAh && b.uAh>c.uAh && c.uAh>0 && a.mV>0 && b.mV>0 && c.mV>0 &&
                a.mV<=10000 && b.mV<=10000 && c.mV<=10000) {
            double nWh=(a.uAh-b.uAh)*((double)a.mV+b.mV)/2+(b.uAh-c.uAh)*((double)b.mV+c.mV)/2;
            if (plausible(nWh*0.0036,seconds))
                return fmt("circa %.0f mJ/token (carica e tensione)",nWh*0.0036/TOKENS);
        }
        return "n.d.";
    }

    private static void check(BooleanSupplier stop) {
        if (stop.getAsBoolean()) throw new IllegalStateException("Test interrotto per pausa, temperatura o memoria");
    }

    private static double median(double[][] rows,int col) {
        double[] a=new double[LAYERS];
        for (int i=0;i<LAYERS;i++) a[i]=rows[i][col];
        Arrays.sort(a);
        return (a[17]+a[18])/2;
    }

    static final class Result {
        final String summary,full;
        Result(String shortText,String report) { summary=shortText; full=report; }
    }

    static Result run(Engine engine,int fd,Bpe bpe,BooleanSupplier stop,Consumer<String> progress,
                      Supplier<Battery> battery) {
        try {
            int[] prompt=bpe.prompt("quanto fa 4+4",false);
            int[][] ids=new int[2][TOKENS];
            StringBuilder info=new StringBuilder("Shinkei Lab 0.16 · Impulsi · 36 livelli\nCPU · 5 thread · A originale · Cache 512 · LoRA spento");
            for (int pass=0;pass<2;pass++) {
                check(stop);
                String label=pass==0 ? "Originale" : "Originale con raccolta";
                progress.accept(label+" · preparazione");
                engine.open(fd,THREADS,false,512,pass==1);
                engine.preferFast(false);
                engine.useThreads(THREADS);
                check(stop);
                engine.warmUp(prompt,(id,pos)->!stop.getAsBoolean());
                check(stop);
                int[] out=ids[pass], count={0};
                Battery[] sample=new Battery[3];
                sample[0]=battery.get();
                long start=System.nanoTime();
                engine.trial(prompt,TOKENS,pass==1,(id,pos)->{
                    if (id>=0) {
                        out[count[0]++]=id;
                        if (count[0]==16) sample[1]=battery.get();
                        if (count[0]%4==0) progress.accept(label+" · "+count[0]+"/32");
                    }
                    return !stop.getAsBoolean();
                });
                double seconds=(System.nanoTime()-start)/1e9;
                sample[2]=battery.get();
                check(stop);
                if (count[0]!=TOKENS) throw new IllegalStateException("Generazione incompleta");
                info.append(fmt("\n%s · %.2f s · %s",label,seconds,energy(sample[0],sample[1],sample[2],seconds)));
            }
            if (!Arrays.equals(ids[0],ids[1])) {
                int pos=0;
                while (ids[0][pos]==ids[1][pos]) pos++;
                throw new IllegalStateException("Raccolta diversa dall’originale a T"+(pos+1)+". Misura annullata.");
            }
            info.append("\nToken identici con e senza raccolta · 32/32")
                .append("\nEnergia dell’intero telefono, lettura del prompt inclusa. Riscaldamento e test dei calcoli esclusi.");
            double[][] rows=new double[LAYERS][];
            double error=0,norm=0,setup=0;
            int parity=0,beatDense=0,beatQ6=0,beatBits=0;
            StringBuilder details=new StringBuilder("\n\nLivelli da 1 a 36 · gruppi saltati · µs per Q6 / INT8 / bit / gruppi");
            for (int i=0;i<LAYERS;i++) {
                check(stop);
                progress.accept("Impulsi · livello "+(i+1)+"/36");
                double[] r=rows[i]=engine.measureLayer(i);
                if (r==null || r.length!=21 || r[10]!=38912) throw new IllegalStateException("Misura FFN incompleta");
                for (double v:r) if (!Double.isFinite(v) || v<0) throw new IllegalStateException("Misura FFN non valida");
                if (r[2]>r[12] || r[12]>r[15] || r[15]>r[18] || r[18]>100)
                    throw new IllegalStateException("Gruppi FFN incoerenti");
                error+=r[7]; norm+=r[8]; setup+=r[9]; parity+=(int)r[10];
                if (r[6]<r[4]) beatDense++;
                if (r[6]<r[3]) beatQ6++;
                if (r[5]<r[4]) beatBits++;
                details.append(fmt("\n%02d · %.2f%% · %.1f / %.1f / %.1f / %.1f",i+1,r[2],r[3],r[4],r[5],r[6]));
            }
            check(stop);
            info.append("\n\nFFN · 1 thread · 128 righe su 2.560 × 9.728 ingressi per livello")
                .append("\nCampioni a T8, T16, T24, T32 · mediane su 5 giri e 36 livelli")
                .append(fmt("\nZeri prima / dopo INT8 · %.3f%% / %.2f%%",median(rows,11),median(rows,1)))
                .append(fmt("\nBit inattivi · %.2f%%\nGruppi di 4 saltati · %.2f%%",median(rows,0),median(rows,2)))
                .append(fmt("\nQ6_K · %.1f µs\nINT8 denso · %.1f µs",median(rows,3),median(rows,4)))
                .append(fmt("\nImpulsi a bit · %.1f µs\nGruppi attivi INT8 · %.1f µs",median(rows,5),median(rows,6)))
                .append(fmt("\nGruppi più rapidi di INT8 · %d/36 · di Q6_K · %d/36",beatDense,beatQ6))
                .append(fmt("\nImpulsi a bit più rapidi di INT8 · %d/36",beatBits))
                .append(fmt("\nSomme identiche a INT8 per metodo · %,d/%,d",parity,parity))
                .append(fmt("\nScarto relativo L2 da Q6_K · %.3f%%\nPreparazione pesi esclusa · %.0f ms",100*Math.sqrt(error/norm),setup))
                .append("\n\nProve con perdita · si saltano i gruppi con tutti i valori entro la soglia in modulo.")
                .append("\nSoglia INT8 · saltati · tempo · scarto L2 da Q6_K");
            for (int k=0;k<3;k++) {
                int col=12+3*k;
                double loss=0;
                for (double[] r:rows) loss+=r[col+2];
                info.append(fmt("\n%d · %.2f%% · %.1f µs · %.3f%%",4<<k,median(rows,col),
                        median(rows,col+1),100*Math.sqrt(loss/norm)));
            }
            info.append("\nScarto sulle proiezioni campionate. Qualità delle risposte non misurata.")
                .append("\n\nNNAPI · ").append(Engine.devices())
                .append("\nSolo elenco dei dispositivi visibili. NPU non utilizzata.")
                .append(details);
            String summary=fmt("Impulsi · 36 livelli · 32/32 token identici\n\n"
                    +"Bit inattivi · %.2f%%\nGruppi di 4 saltati · %.2f%%\n"
                    +"\nTempo mediano su 128 righe, in µs\nQ6_K · %.1f\nINT8 · %.1f\nImpulsi a bit · %.1f\nGruppi attivi · %.1f\n\n"
                    +"Gruppi più rapidi di Q6_K in %d livelli su 36.\nScarto L2 da Q6_K · %.3f%%",
                    median(rows,0),median(rows,2),median(rows,3),median(rows,4),median(rows,5),
                    median(rows,6),beatQ6,100*Math.sqrt(error/norm));
            return new Result(summary,info.toString());
        } finally { engine.close(); }
    }
    private LayerTest() {}
}
