package it.kasumi.shinkei;

import java.util.Arrays;
import java.util.Locale;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.function.IntSupplier;

/** Matched runs with reversed order in the second pair. No user text or IDs in reports. */
final class StorageTest {
    private static final int TOKENS=16;
    private static String fmt(String pattern,Object... args) { return String.format(Locale.ITALY,pattern,args); }
    private static void guard(BooleanSupplier stop,IntSupplier memory) {
        AcceleratorTest.check(stop);
        if (memory.getAsInt()<768) throw new IllegalStateException("Memoria disponibile insufficiente");
    }
    static final class Pass {
        final int[] ids=new int[TOKENS];
        final long[][] phases=new long[TOKENS][4];
        final long[] gaps=new long[TOKENS-1];
        long begin,end,first,last,faults,slowNs;
        int n,slow,withFault,thermalStart,thermalEnd;
        boolean known=true;
        void add(int id,long now,long[] counters) {
            if (n>=TOKENS || (n>0 && now<=last)) throw new IllegalStateException("Sequenza non valida");
            if (n==0) first=now;
            else {
                long gap=gaps[n-1]=now-last;
                long f=counters[11]<0 || counters[12]<0 ? -1 : counters[11]+counters[12];
                if (f<0) known=false;
                else faults+=f;
                if (gap>=450000000L) {
                    slow++; slowNs+=gap;
                    if (f>0) withFault++;
                }
            }
            System.arraycopy(counters,9,phases[n],0,4);
            ids[n++]=id; last=now;
        }
        private static String count(long value) { return value<0 ? "n.d." : Long.toString(value); }
        private static String phase(int token,long[] metrics,int off) {
            return fmt("\nT%d · livelli %.1f ms · uscita %.1f ms · fault %s / %s",token,
                metrics[off]/1e6,metrics[off+1]/1e6,count(metrics[off+2]),count(metrics[off+3]));
        }
        String partial(String label,long[] metrics,int margin,int thermal) {
            StringBuilder text=new StringBuilder(fmt("\n\n%s · prova incompleta · %d/%d token registrati\n"+
                "Margine RAM %s · term. %d → %d",label,n,TOKENS,margin<0 ? "n.d." : margin+" MiB",
                thermalStart,thermal));
            if (metrics!=null && metrics[14]>=0) text.append(" · GGUF residente ").append(metrics[14]/1024).append(" MiB");
            if (n>0) text.append(fmt("\nPrimo token %.2f s · fault maggiori livelli / uscita",(first-begin)/1e9));
            for (int j=0;j<n;j++) text.append(phase(j+1,phases[j],0));
            // The guard sees the native callback before the listener. If it stops
            // decode the final projection is still observable until close().
            if (begin!=0 && metrics!=null && metrics[3]==n+1 && n<TOKENS)
                text.append(phase(n+1,metrics,9)).append(" · interrotto prima della registrazione");
            text.append("\nNessun confronto di velocità.");
            return text.toString();
        }
        long decode() { return last-first; }
        long total() { return end-begin; }
        String report(String label,Pass reference,long open,long warm,long[] metrics,String baseline) {
            if (n!=TOKENS || metrics[3]!=TOKENS || metrics[4]!=0 || decode()<=0)
                throw new IllegalStateException("Generazione incompleta");
            int same=0;
            for (int i=0;i<n;i++) if (ids[i]==reference.ids[i]) same++;
            long[] sorted=gaps.clone();
            Arrays.sort(sorted);
            return fmt("%s · %.2f s con prompt · primo token %.2f s · term. %d → %d\n"+
                "Apertura %.2f s · riscaldamento %.2f s · entrambi esclusi\n"+
                "T2–T16 · %.2f tok/s · mediana %.1f ms · max %.1f ms\n"+
                "Intervalli ≥450 ms · %d/15 · %.2f s · con fault %s\n"+
                "Fault maggiori T2–T16 · %s · GGUF finale %s · token uguali a %s %d/16",
                label,total()/1e9,(first-begin)/1e9,thermalStart,thermalEnd,open/1e9,warm/1e9,
                15e9/decode(),sorted[7]/1e6,sorted[14]/1e6,slow,slowNs/1e9,
                known ? Integer.toString(withFault) : "n.d.",known ? Long.toString(faults) : "n.d.",
                metrics[14]<0 ? "n.d." : metrics[14]/1024+" MiB",baseline,same);
        }
    }
    static boolean wins(Pass a,Pass b) {
        // Require repeatable improvement in both latency and throughput.
        return a.total()<=0.90*b.total() && a.decode()<=0.90*b.decode() && a.slowNs<=b.slowNs;
    }
    private static String row(String name,Pass a,Pass b) {
        return fmt("%s · %.2f s con prompt (media) · %.2f tok/s · pause %d/30 (%.2f s) · fault %s",
            name,(a.total()+b.total())/2e9,30e9/(a.decode()+b.decode()),a.slow+b.slow,
            (a.slowNs+b.slowNs)/1e9,a.known && b.known ? Long.toString(a.faults+b.faults) : "n.d.");
    }
    static String summary(Pass[] p) {
        if (p.length!=2 && p.length!=4) throw new IllegalArgumentException();
        boolean stable=true;
        for (Pass a:p) {
            if (a==null || a.n!=TOKENS || a.decode()<=0 || a.total()<a.decode() || !Arrays.equals(a.ids,p[0].ids))
                return "Sequenze diverse o incomplete. Nessuna indicazione.";
            if (a.thermalStart<0 || a.thermalStart>=2 || a.thermalStart!=a.thermalEnd ||
                a.thermalStart!=p[0].thermalStart) stable=false;
        }
        Pass d=p[0], e=p[p.length-1];
        String rows="Shinkei 0.30 · "+p.length+" × 16 token identici · CPU 5\n"+row("Documento",d,e);
        if (p.length==2) return rows+"\nSolo documento. Nessun confronto con la copia.";
        Pass a=p[1], b=p[2];
        String advice=!stable ? "Temperatura variabile, elevata o non disponibile. Esito incerto." :
                wins(a,d) && wins(b,e) ? "Copia privata più rapida in entrambe le coppie. Puoi usarla in chat." :
                wins(d,a) && wins(e,b) ? "Documento più rapido in entrambe le coppie. Preferisci il documento." :
                "Nessun vantaggio netto e ripetuto. Mantieni la sorgente attuale.";
        return rows+"\n"+row("Copia",a,b)+fmt("\nTempo copia vs documento · totale %+.1f%% · T2–T16 %+.1f%%\n",
            (a.total()+b.total())*100.0/(d.total()+e.total())-100,
            (a.decode()+b.decode())*100.0/(d.decode()+e.decode())-100)+advice;
    }
    static LayerTest.Result run(Engine engine,int document,int mirror,Bpe bpe,BooleanSupplier stop,
            Consumer<String> progress,IntSupplier thermal,IntSupplier memory,Consumer<String> checkpoint) {
        return measure(engine,document,mirror,bpe,stop,progress,thermal,memory,checkpoint,false);
    }
    static LayerTest.Result windows(Engine engine,int document,Bpe bpe,BooleanSupplier stop,
            Consumer<String> progress,IntSupplier thermal,IntSupplier memory,Consumer<String> checkpoint) {
        return measure(engine,document,-1,bpe,stop,progress,thermal,memory,checkpoint,true);
    }
    static String windowSummary(Pass[] p) {
        if (p.length!=4) throw new IllegalArgumentException();
        boolean stable=true, pressure=false;
        for (Pass a:p) {
            if (a==null || a.n!=TOKENS || a.decode()<=0 || a.total()<a.decode() || !Arrays.equals(a.ids,p[0].ids))
                return "Sequenze diverse o incomplete. Nessun confronto di velocità.";
            if (a.thermalStart<0 || a.thermalStart>=2 || a.thermalStart!=a.thermalEnd ||
                a.thermalStart!=p[0].thermalStart) stable=false;
            if (!a.known || a.faults>0) pressure=true;
        }
        Pass a=p[0], b=p[1], c=p[2], d=p[3];
        String note=!stable ? "Stato termico variabile o sconosciuto." :
                pressure ? "Fault maggiori presenti o non misurabili. Tempi da interpretare con cautela." :
                wins(b,a) && wins(c,d) ? "0.26 più rapida in entrambe le coppie." :
                wins(a,b) && wins(d,c) ? "0.23 più rapida in entrambe le coppie." :
                "Nessun vantaggio netto e ripetuto.";
        return "Shinkei 0.30 · Cache attenzione · 4 × 16 token identici · CPU 5\n"+
            row("0.23",a,d)+"\n"+row("0.26",b,c)+
            fmt("\nTempo 0.26 vs 0.23 · totale %+.1f%% · T2–T16 %+.1f%%\n",
                (b.total()+c.total())*100.0/(a.total()+d.total())-100,
                (b.decode()+c.decode())*100.0/(a.decode()+d.decode())-100)+note;
    }
    private static LayerTest.Result measure(Engine engine,int document,int mirror,Bpe bpe,BooleanSupplier stop,
            Consumer<String> progress,IntSupplier thermal,IntSupplier memory,Consumer<String> checkpoint,boolean window) {
        String[] labels=window ? new String[]{"A1","D1","D2","A2"} : mirror>=0 ? new String[]{"D1","P1","P2","D2"} : new String[]{"D1","D2"};
        Pass[] passes=new Pass[labels.length];
        int[] prompt=bpe.prompt("quanto fa 4+4",false);
        StringBuilder report=new StringBuilder(window ?
            "Shinkei Lab 0.30 · Cache attenzione · CPU 5 thread · 512 posizioni\n"+
            "A · metodo 0.23. D · metodo 0.26. Test breve, sotto le soglie di cambio. Stesso GGUF originale. Cache di sistema non svuotata." :
            "Shinkei Lab 0.30 · Memoria GGUF · CPU 5 thread\n"+
            "A originale · cache 512 · LoRA ed enn spenti\nD documento · P copia privata. Cache di sistema non svuotata.");
        for (int i=0;i<labels.length;i++) {
            String tag=labels[i]+" · "+(i+1)+"/"+labels.length;
            Pass a=passes[i]=new Pass();
            guard(stop,memory);
            try {
                progress.accept(tag+" · Apertura");
                a.thermalStart=thermal.getAsInt();
                long start=System.nanoTime();
                if (window) engine.openWindowTest(document,labels[i].startsWith("A"));
                else engine.open(labels[i].startsWith("P") ? mirror : document,5,false,512);
                engine.preferFast(false);
                engine.useThreads(5);
                long open=System.nanoTime()-start;
                guard(stop,memory);
                progress.accept(tag+" · Riscaldamento");
                start=System.nanoTime();
                engine.warmUp(prompt,(id,pos)->!stop.getAsBoolean());
                long warm=System.nanoTime()-start;
                guard(stop,memory);
                progress.accept(tag+" · Generazione");
                a.begin=System.nanoTime();
                engine.run(prompt,TOKENS,false,(id,pos)->{
                    if (id>=0) a.add(id,System.nanoTime(),engine.fastCounters());
                    return !stop.getAsBoolean();
                });
                a.end=System.nanoTime();
                AcceleratorTest.check(stop);
                a.thermalEnd=thermal.getAsInt();
                report.append("\n\n").append(a.report(labels[i],passes[0],open,warm,engine.counters(),labels[0]));
            } catch (PressureGuard.Pause pause) {
                if (window) {
                    long[] last=engine.ready(5) ? engine.counters() : null;
                    checkpoint.accept(report.toString()+a.partial(labels[i],last,memory.getAsInt(),thermal.getAsInt()));
                }
                throw pause;
            } finally { engine.close(); }
            checkpoint.accept(report.toString());
        }
        String brief=window ? windowSummary(passes) : summary(passes);
        report.append("\n\n").append(brief).append("\nIndicazione solo con almeno il 10% di tempo in meno in entrambe le coppie, "+
            "sia con prompt sia durante la generazione, senza aumentare il tempo nelle pause ≥450 ms. "+
            (window ? "Due prove per metodo. Chat invariata." : "Due prove per file. Chat invariata."));
        return new LayerTest.Result(brief,report.toString());
    }
    private StorageTest() {}
}
