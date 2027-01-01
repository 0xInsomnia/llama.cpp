package it.kasumi.shinkei;

import java.util.Arrays;
import java.util.Locale;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.function.IntSupplier;
import java.util.function.Supplier;

/** A single CPU generation followed by matched, detached projection replays. */
final class PairedTest {
    private static final int TOKENS=16, ROUNDS=4, FIELDS=7, BLOCKS=TOKENS*ROUNDS;
    private static final int[] LAYERS={3,4,36};
    private static String fmt(String pattern,Object... args) {
        return String.format(Locale.ITALY,pattern,args);
    }
    private static double median(double[] a,int n) {
        if (n<1) throw new IllegalArgumentException();
        double[] copy=Arrays.copyOf(a,n);
        Arrays.sort(copy);
        return (copy[(n-1)/2]+copy[n/2])*0.5;
    }
    private static double change(double b,double c) { return 100*(c/b-1); }

    // One timing vote per input. The quartet always includes both orders.
    static final class Layer {
        final double[] b=new double[TOKENS],c=new double[TOKENS],delta=new double[TOKENS];
        final double[] firstB=new double[BLOCKS],firstC=new double[BLOCKS],clean=new double[BLOCKS];
        int wins,noFault,unknown;
        double skipped;
        Layer(long[] rows) {
            if (rows==null || rows.length!=FIELDS*BLOCKS) throw new IllegalStateException("Raccolta B/C incompleta");
            double[] tb=new double[ROUNDS],tc=new double[ROUNDS],diff=new double[ROUNDS];
            for (int t=0;t<TOKENS;t++) {
                for (int r=0;r<ROUNDS;r++) {
                    int k=t*ROUNDS+r,i=FIELDS*k;
                    long faults=rows[i+4],silent=rows[i+5],order=rows[i+6];
                    if (order!=(t+r)%2 || silent<0 || silent>2432 || (r>0 && silent!=rows[i+5-FIELDS]) ||
                            faults< -1 || rows[i]<=0 || rows[i+1]<=0 || rows[i+2]<=0 || rows[i+3]<=0)
                        throw new IllegalStateException("Misure B/C incoerenti");
                    tb[r]=(rows[i]+(double)rows[i+2])/2000;
                    tc[r]=(rows[i+1]+(double)rows[i+3])/2000;
                    diff[r]=change(tb[r],tc[r]);
                    int j=order==0 ? i : i+2, l=order==0 ? i+2 : i;
                    firstB[k]=change(rows[j],rows[j+1]);
                    firstC[k]=change(rows[l],rows[l+1]);
                    if (faults==0) clean[noFault++]=diff[r];
                    if (faults<0) unknown++;
                    skipped+=silent;
                }
                b[t]=median(tb,ROUNDS);
                c[t]=median(tc,ROUNDS);
                delta[t]=median(diff,ROUNDS);
                if (delta[t]<0) wins++;
            }
            skipped*=100.0/(BLOCKS*2432);
        }
        String report(int level) {
            double bc=median(firstB,BLOCKS),cb=median(firstC,BLOCKS);
            return fmt("Livello %02d · gruppi saltati %.2f%%\nB %.1f µs · C %.1f µs · C / B %+.2f%%"+
                    "\nC più rapido su %d/16 ingressi · uscite uguali 128/128 coppie"+
                    "\nB prima %+.2f%% · C prima %+.2f%%%s"+
                    "\nSerie senza fault maggiori %d/64 · C / B %s · contatore n.d. in %d",
                    level,skipped,median(b,TOKENS),median(c,TOKENS),median(delta,TOKENS),wins,
                    bc,cb,bc*cb<0 ? " · segno opposto" : "",noFault,
                    noFault==0 ? "n.d." : fmt("%+.2f%%",median(clean,noFault)),unknown);
        }
    }

    static String summary(Layer[] layers) {
        double[] b=new double[TOKENS],c=new double[TOKENS],ratio=new double[TOKENS];
        int wins=0;
        for (int i=0;i<TOKENS;i++) {
            for (Layer l:layers) { b[i]+=l.b[i]; c[i]+=l.c[i]; }
            ratio[i]=change(b[i],c[i]);
            if (ratio[i]<0) wins++;
        }
        return fmt("Somma delle tre proiezioni · mediane su 16 ingressi\n"+
                "B Tutti %.3f ms · C Attivi %.3f ms\n"+
                "Tempo C rispetto a B · %+.2f%% · C più rapido su %d/16 ingressi\n"+
                "Tempo C rispetto a B per livello\n03 · %+.2f%%     04 · %+.2f%%     36 · %+.2f%%\n"+
                "Uscite uguali · 384/384 coppie\n"+
                "Misura limitata alle tre proiezioni. Nessuna stima del risparmio in chat.",
                median(b,TOKENS)/1000,median(c,TOKENS)/1000,median(ratio,TOKENS),wins,
                median(layers[0].delta,TOKENS),median(layers[1].delta,TOKENS),median(layers[2].delta,TOKENS));
    }

    private static final class Trace {
        int n,slow,withFault,unknown,longest;
        long first,last,max,slowNs,slowFault,totalFault;
        final double[] gaps=new double[31];
        void add(long at,long[] v) {
            if (++n==1) first=at;
            else {
                long gap=at-last;
                gaps[n-2]=gap/1e6;
                if (gap>max) { max=gap; longest=n; }
                long f=(v[11]<0 || v[12]<0) ? -1 : v[11]+v[12];
                if (f>=0) totalFault+=f;
                else unknown++;
                if (gap>=450000000L) {
                    slow++;
                    slowNs+=gap;
                    if (f>0) { withFault++; slowFault+=f; }
                }
            }
            last=at;
        }
        String report(long begin,long end,long[] stats,int from,int to) {
            if (n!=32 || first>=last || stats[3]!=32 || stats[4]!=0)
                throw new IllegalStateException("Generazione originale incompleta");
            String faultText=unknown==0 ? fmt("%d/%d intervalli lunghi con fault · %d su %d fault",
                    withFault,slow,slowFault,totalFault) : "n.d.";
            if (slow==0 && unknown==0) faultText=totalFault+" fault · nessun intervallo lungo";
            return fmt("Originale · 32 token in %.2f s · primo %.2f s · term. %d → %d"+
                "\nT2–T32 · %.2f tok/s · mediana %.1f ms · max %.1f ms a T%d"+
                "\nIntervalli ≥450 ms · %d/31 · %.2f s su %.2f s"+
                "\nFault maggiori durante il calcolo T2–T32 · %s\nGGUF residente a fine generazione · %s",
                (end-begin)/1e9,(first-begin)/1e9,from,to,31e9/(last-first),median(gaps,31),max/1e6,longest,
                slow,slowNs/1e9,(last-first)/1e9,faultText,stats[14]<0 ? "n.d." : (stats[14]/1024)+" MiB");
        }
    }

    private static void guard(BooleanSupplier stop,IntSupplier headroom) {
        AcceleratorTest.check(stop);
        if (headroom.getAsInt()<768) throw new IllegalStateException("Memoria disponibile insufficiente");
    }
    static LayerTest.Result run(Engine engine,int fd,Bpe bpe,BooleanSupplier stop,
                                Consumer<String> progress,Supplier<LayerTest.Battery> battery,
                                IntSupplier thermal,IntSupplier headroom,Consumer<String> checkpoint) {
        try {
            guard(stop,headroom);
            int[] prompt=bpe.prompt("quanto fa 4+4",false);
            progress.accept("Apertura · CPU a 5 thread");
            engine.open(fd,5,false,512,true);
            engine.preferFast(false);
            engine.useThreads(5);
            guard(stop,headroom);
            progress.accept("Generazione originale · 0/32");
            Trace trace=new Trace();
            AcceleratorTest.Meter meter=new AcceleratorTest.Meter();
            int from=thermal.getAsInt();
            long begin,end;
            try (AcceleratorTest.Meter active=meter) {
                active.start(battery);
                begin=System.nanoTime();
                engine.capturePairs(prompt,(id,pos)->{
                    if (id>=0) {
                        trace.add(System.nanoTime(),engine.fastCounters());
                        if (trace.n==16) active.sample(battery,true);
                        if (trace.n%4==0) progress.accept("Generazione originale · "+trace.n+"/32");
                    }
                    return !stop.getAsBoolean();
                });
                end=System.nanoTime();
                active.sample(battery,false);
            }
            AcceleratorTest.check(stop);
            StringBuilder report=new StringBuilder("Shinkei Lab 0.25 · B/C sugli stessi ingressi\n")
                .append("CPU 5 thread · cache 512 · LoRA ed enn spenti\n")
                .append(trace.report(begin,end,engine.counters(),from,thermal.getAsInt()))
                .append("\nEnergia telefono · ").append(meter.report())
                .append("\nSolo generazione originale con prompt e raccolta, senza preriscaldamento.");
            checkpoint.accept(report.toString());
            guard(stop,headroom);
            progress.accept("Copia delle tre matrici e rilascio del modello");
            engine.detachReplay();
            report.append("\n\nGGUF rilasciato · B Tutti e C Attivi, stessi pesi INT8\n")
                .append("C salta le quartine nulle iniziali e legge il resto in sequenza.\nOrdine dei gruppi da T1–T16. Ingressi T17–T32.\n")
                .append("4 serie per ingresso · BCCB e CBBC · meno tempo è meglio.\n")
                .append("Preparazione pesi e riscaldamento esclusi.");
            Layer[] layers=new Layer[LAYERS.length];
            for (int i=0;i<LAYERS.length;i++) {
                guard(stop,headroom);
                int depth=LAYERS[i];
                progress.accept("Confronto B/C · livello "+depth);
                layers[i]=new Layer(engine.pairLayer(depth-1));
                AcceleratorTest.check(stop);
                report.append("\n\n").append(layers[i].report(depth));
                checkpoint.accept(report.toString());
            }
            String summary=summary(layers);
            return new LayerTest.Result(summary,report+"\n\n"+summary);
        } finally { engine.close(); }
    }
    private PairedTest() {}
}
