package it.kasumi.shinkei;

import java.util.Arrays;
import java.util.Locale;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.function.IntSupplier;
import java.util.function.Supplier;

/** Fixed-input, isolated full-model experiment. No engine survives the test. */
final class StripeTest {
    private static String fmt(String pattern,Object... args) {
        return String.format(Locale.ITALY,pattern,args);
    }
    private static final String[] LABEL={"A1","B1","C1","C2","B2","A2"};
    private static final int[] MODE={0,1,2,2,1,0};
    private static final int STEPS=31, GROUPS=9728/16;
    private static final class Pass {
        final int[] ids=new int[32];
        final long[] intervals=new long[STEPS];
        long begin,first,last,elapsed,total,faults;
        int n,hot,cold;
        String energy;
        long[] calls;
        double rate() { return STEPS*1e9/elapsed; }
        String report(int index,int[] original) {
            long[] times=intervals.clone();
            Arrays.sort(times);
            int pauses=0,firstChange=0;
            for (long t:times) if (t>=450000000L) pauses++;
            for (int i=0;i<32;i++) if (ids[i]!=original[i]) { firstChange=i+1; break; }
            String text=fmt("%s · %.2f tok/s · %.2f s totali · term. %d → %d"+
                "\nPrimo token %.2f s · T2–T32 %.2f s · fault maggiori %s"+
                "\nIntervalli · mediana %.1f ms · P95 %.1f ms · max %.1f ms · ≥450 ms %d"+
                "\nScelte uguali ad A1 · %d/32",LABEL[index],rate(),total/1e9,cold,hot,
                (first-begin)/1e9,elapsed/1e9,faults<0 ? "n.d." : Long.toString(faults),
                times[15]/1e6,times[29]/1e6,times[30]/1e6,pauses,same(ids,original));
            if (firstChange!=0) text+=" · prima differenza T"+firstChange;
            if (calls!=null) {
                text+=fmt("\nProiezioni Q6_K · %d/62",calls[1]+calls[2]);
                if (MODE[index]==2)
                    text+=fmt("\nGruppi saltati L03 / L04 · %.2f%% / %.2f%%",
                        skipped(calls[3]),skipped(calls[4]));
            }
            return text+"\nEnergia telefono · "+energy;
        }
    }
    private static double skipped(long n) { return 100.0*n/(STEPS*GROUPS); }
    private static int same(int[] a,int[] b) {
        int count=0;
        for (int i=0;i<a.length;i++) if (a[i]==b[i]) count++;
        return count;
    }

    private static Pass measure(Engine e,int index,int[] prompt,int[] reference,
                                BooleanSupplier stop,Consumer<String> progress,
                                Supplier<LayerTest.Battery> battery,IntSupplier thermal) {
        int mode=MODE[index];
        Pass p=new Pass();
        p.cold=thermal.getAsInt();
        progress.accept(LABEL[index]+" · Lettura del prompt");
        long faults=e.fastCounters()[0];
        AcceleratorTest.Meter meter=new AcceleratorTest.Meter();
        try (AcceleratorTest.Meter active=meter) {
            active.start(battery);
            p.begin=System.nanoTime();
            e.stripePass(prompt,mode,reference,(id,pos)->{
                if (id>=0) {
                    long at=System.nanoTime();
                    if (p.n==0) p.first=at;
                    else p.intervals[p.n-1]=at-p.last;
                    p.last=at;
                    p.ids[p.n++]=id;
                    if (p.n==16) active.sample(battery,true);
                    if (p.n%8==0) progress.accept(LABEL[index]+" · "+p.n+"/32");
                }
                return !stop.getAsBoolean();
            });
            p.total=System.nanoTime()-p.begin;
            active.sample(battery,false);
        }
        long[] end=e.fastCounters();
        p.hot=thermal.getAsInt();
        AcceleratorTest.check(stop);
        p.faults=faults>=0 && end[0]>=faults ? end[0]-faults : -1;
        p.elapsed=p.last-p.first;
        p.energy=meter.report();
        if (p.n!=32 || p.elapsed<=0 || end[3]!=32 || end[4]!=0)
            throw new IllegalStateException("Sequenza CPU incompleta");
        if (mode!=0) {
            p.calls=e.stripes(false);
            if (p.calls.length!=6 || p.calls[5]!=5120) throw new IllegalStateException("Contatori FFN non validi");
            for (int i=1;i<=2;i++)
                if (p.calls[i]!=STEPS || p.calls[i+2]<0 || p.calls[i+2]>STEPS*GROUPS ||
                    (mode==1 && p.calls[i+2]!=0)) throw new IllegalStateException("Conteggio FFN incoerente");
        }
        return p;
    }

    static String delta(String title,long a,long b,long a2,long b2) {
        int wins=(b<a ? 1 : 0)+(b2<a2 ? 1 : 0);
        return fmt("%s · %+.2f%% · più rapido in %d/2",title,
                100*((b+(double)b2)/(a+(double)a2)-1),wins);
    }

    private static String compare(Pass[] p,double preparation) {
        int match=same(p[1].ids,p[2].ids)+same(p[4].ids,p[3].ids);
        boolean repeat=true;
        for (int i=0;i<3;i++) repeat&=Arrays.equals(p[i].ids,p[5-i].ids);
        StringBuilder text=new StringBuilder("Generazione · T2–T32 · due prove per modalità\n");
        for (int i=0;i<3;i++)
            text.append(fmt("%c · %.2f tok/s%s",'A'+i,2*STEPS*1e9/(p[i].elapsed+p[5-i].elapsed),i==2 ? "\n" : "     "));
        text.append("Variazione del tempo · meno è meglio\n")
            .append(delta("B / A",p[0].elapsed,p[1].elapsed,p[5].elapsed,p[4].elapsed)).append('\n')
            .append(delta("C / B",p[1].elapsed,p[2].elapsed,p[4].elapsed,p[3].elapsed)).append('\n')
            .append(delta("C / A",p[0].elapsed,p[2].elapsed,p[5].elapsed,p[3].elapsed))
            .append(fmt("\nScelte uguali B e C · %d/64",match))
            .append(fmt("\nScelte uguali B e A1 · %d/64",same(p[1].ids,p[0].ids)+same(p[4].ids,p[0].ids)));
        double original=(p[0].total+p[5].total)/2e9;
        double candidate=(p[2].total+p[3].total)/2e9;
        text.append(fmt("\nMedia con prompt · A %.2f s · C %.2f s",original,candidate))
            .append(fmt("\nVerifica e preparazione di C · %.3f s",preparation))
            .append(fmt("\nStima su una richiesta · C %.2f s con preparazione · %+.2f%% su A",
                candidate+preparation,100*((candidate+preparation)/original-1)));
        int[] slow=new int[3];
        for (int i=0;i<p.length;i++)
            for (long gap:p[i].intervals) if (gap>=450000000L) slow[MODE[i]]++;
        if (slow[0]+slow[1]+slow[2]>0)
            text.append(fmt("\nIntervalli ≥450 ms · A %d · B %d · C %d",slow[0],slow[1],slow[2]))
                .append("\nI tempi includono le pause. Il test B/C separato usa INT8 e non è direttamente confrontabile.");
        if (!repeat) text.append("\nAttenzione · scelte non ripetibili");
        if (same(p[1].ids,p[0].ids)+same(p[4].ids,p[0].ids)!=64) text.append("\nAttenzione · scelte diverse da GGML");
        if (match!=64) text.append("\nAttenzione · differenze tra B e C");
        text.append("\nDue prove per modalità. La qualità delle risposte resta da misurare.");
        return text.toString();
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
            progress.accept("Riscaldamento CPU");
            engine.warmUp(prompt,(id,pos)->!stop.getAsBoolean());
            guard(stop,headroom);
            progress.accept("Verifica bit per bit · livelli 3 e 4");
            long start=System.nanoTime();
            long[] info=engine.stripes(true);
            double setup=(System.nanoTime()-start)/1e9;
            if (info.length!=6 || info[5]!=5120 || info[0]<=0 || info[0]>32768)
                throw new IllegalStateException("Verifica Q6_K incompleta");
            StringBuilder report=new StringBuilder("Shinkei Lab 0.24 · Q6_K diretto · CPU 5 thread\n")
                .append("A · GGML originale\nB · Q6_K tutti i gruppi\nC · Q6_K salta i gruppi di 16 zeri\n")
                .append("Livelli 3 e 4 · cache 512 · LoRA ed enn spenti\n")
                .append("Stessi ingressi di A1. Prompt e T1 originali. Modifiche solo a T2–T32.\n")
                .append(fmt("Controllo iniziale · %d/5120 risultati identici bit per bit a GGML\n",info[5]))
                .append(fmt("Pesi letti dal GGUF · piani e ingressi %.2f KiB · verifica e preparazione %.3f s\n",
                        info[0]/1024.,setup))
                .append("Energia e fault includono il prompt. Riscaldamento e verifica esclusi dai tempi per passaggio.");
            checkpoint.accept(report.toString());
            Pass[] p=new Pass[LABEL.length];
            for (int i=0;i<p.length;i++) {
                guard(stop,headroom);
                p[i]=measure(engine,i,prompt,i==0 ? null : p[0].ids,stop,progress,battery,thermal);
                report.append("\n\n").append(p[i].report(i,p[0].ids));
                checkpoint.accept(report.toString());
            }
            String summary=compare(p,setup);
            return new LayerTest.Result(summary,report+"\n\n"+summary);
        } finally {
            engine.close();
        }
    }
    private StripeTest() {}
}
