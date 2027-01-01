package it.kasumi.shinkei;

import java.io.File;
import java.util.Arrays;
import java.util.Locale;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.function.IntSupplier;

/** One disposable CPU engine at a time. Independent of chat text and settings. */
final class GateTest {
    static final int SIZE=16;
    static final int[] ORDER={0,5,6,6,5,0};

    static final class Pass {
        final int[] ids=new int[SIZE];
        int n,thermal,start;
        long first,last,initialFaults,faults,omitted,total;
        double rate() { return (SIZE-1)*1e9/(last-first); }
        boolean clean(int level) {
            return n==SIZE && last>first && level>=0 && start==level && thermal==level && faults==0;
        }
    }
    static int agree(Pass a,Pass b) {
        int count=0;
        for (int i=0;i<SIZE;i++) if (a.ids[i]==b.ids[i]) ++count;
        return count;
    }
    static String summary(Pass[] all) {
        for (int i=0;i<6;i++) {
            if (all[i]==null || !all[i].clean(all[0].start))
                return "Confronto incerto · controlla fault, stato termico e dati mancanti.";
        }
        for (int i=0;i<3;i++) if (agree(all[i],all[5-i])!=SIZE)
            return "Confronto incerto · scelte diverse tra i due passaggi dello stesso profilo.";
        double a=all[0].rate()+all[5].rate(),f=all[1].rate()+all[4].rate(),g=all[2].rate()+all[3].rate();
        String gain=String.format(Locale.ITALY,
                "Medie T2–T16 · A %.2f · F %.2f · G %.2f tok/s\nF su A %+.1f%% · G su A %+.1f%% · G su F %+.1f%%",
                a/2,f/2,g/2,100*(f/a-1),100*(g/a-1),100*(g/f-1));
        boolean win1=all[2].rate()>all[1].rate(),win2=all[3].rate()>all[4].rate();
        return gain+"\nG più rapida di F in "+((win1?1:0)+(win2?1:0))+"/2 confronti. Un solo testo.";
    }
    private static void check(BooleanSupplier stop,IntSupplier thermal,IntSupplier memory,int reserve) {
        if (stop.getAsBoolean()) throw new IllegalStateException("Confronto interrotto");
        if (thermal.getAsInt()>=2 || memory.getAsInt()<reserve)
            throw new IllegalStateException("Temperatura o margine RAM insufficiente per continuare");
    }
    static LayerTest.Result run(Engine e,int fd,Bpe bpe,File dir,String hash,BooleanSupplier stop,
            Consumer<String> progress,IntSupplier thermal,IntSupplier memory,Consumer<String> checkpoint)
            throws Exception {
        int[] prompt=bpe.prompt("Spiega perché il mare è salato.",true);
        int[] text=bpe.prompt("Il mare è salato perché i fiumi trasportano i sali minerali dalle rocce fino al mare. L’acqua evapora e i sali rimangono.",true);
        if (text.length-bpe.prompt("",true).length<SIZE) throw new IllegalStateException("Testo breve");
        int[] target=Arrays.copyOfRange(text,3,3+SIZE);
        StringBuilder out=new StringBuilder("Shinkei Lab 0.29 · A / F / G · Fast · CPU 5 thread · cache 1024\n"+
            "A originale · F Q4 denso · G Q4 a soglia su 36 livelli\n"+
            "Stessi ingressi · 2 ordini · 16 token per prova. Tempi da T2 a T16. Esclusi avvio, conversione e prompt.\n");
        Pass[] all=new Pass[6];
        try {
            // Complete conversion before either order. The first prompt
            // of each measurement touches every dense body matrix.
            check(stop,thermal,memory,768);
            e.openWide(fd,5,1024);
            boolean cached=LocalWeights.attach(e,dir,hash,stop,s->{
                check(stop,thermal,memory,384);
                progress.accept(s);
            },5);
            e.close();
            out.append("\nCache Q4 ").append(cached ? "riusata" : "creata").append(" · 886,5 MiB\n");
            checkpoint.accept(out.toString());
            for (int i=0;i<ORDER.length;i++) {
                int mode=ORDER[i];
                String name=mode==0 ? "A" : mode==5 ? "F" : "G";
                String phase=name+" · "+(i+1)+"/6";
                check(stop,thermal,memory,768);
                progress.accept(phase+" · Apertura");
                e.openWide(fd,5,1024);
                // The verified private cache is immutable for this isolated run.
                if (mode!=0) e.attachQ4(LocalWeights.cache(dir,hash,true),mode);
                e.useThreads(5);
                Pass p=all[i]=new Pass();
                p.start=thermal.getAsInt();
                progress.accept(phase+" · Generazione");
                e.gateReplay(prompt,target,(id,step)->{
                    if (stop.getAsBoolean()) return false;
                    if (id<0) return true;
                    if (p.n==0) {
                        p.initialFaults=e.fastCounters()[0];
                        p.first=System.nanoTime();
                    }
                    p.ids[p.n++]=id;
                    if (p.n==SIZE) p.last=System.nanoTime();
                    return true;
                });
                long[] m=e.fastCounters();
                p.thermal=thermal.getAsInt();
                p.faults=p.initialFaults<0 || m[0]<p.initialFaults ? -1 : m[0]-p.initialFaults;
                p.omitted=m[19];
                p.total=m[21];
                e.close();
                if (p.n!=SIZE || p.last<=p.first || stop.getAsBoolean())
                    throw new IllegalStateException("Confronto interrotto");
                if (mode==6 && (p.total!=(SIZE-1)*36*9728 || p.omitted<=0 || p.omitted>p.total))
                    throw new IllegalStateException("Conteggi FFN incompleti");
                out.append(String.format(Locale.ITALY,"\n%s · %.2f tok/s · term. %d → %d · fault %s",
                    phase,p.rate(),p.start,p.thermal,p.faults<0 ? "n.d." : Long.toString(p.faults)));
                if (mode==6) out.append(String.format(Locale.ITALY," · righe up saltate %.1f%%",100.0*p.omitted/p.total));
                checkpoint.accept(out.toString());
            }
            String brief=summary(all);
            out.append("\n\n").append(brief);
            out.append("\nPrime scelte uguali ad A nel primo giro · F ").append(agree(all[0],all[1]))
                .append("/16 · G ").append(agree(all[0],all[2])).append("/16\nGli ingressi fissati servono a confrontare i tempi. La prova non valuta la qualità di una risposta libera.");
            return new LayerTest.Result(brief,out.toString());
        } finally { e.close(); }
    }
    private GateTest() {}
}
