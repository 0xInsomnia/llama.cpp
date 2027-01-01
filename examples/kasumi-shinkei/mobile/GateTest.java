package it.kasumi.shinkei;

import java.io.File;
import java.util.Arrays;
import java.util.Locale;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.function.IntSupplier;

/** One disposable CPU engine, one shared and verified Q4 mapping. */
final class GateTest {
    static final int SIZE=16,ROWS=36*9728;
    private static final int[] ORDER={5,6,6,5};

    static final class Pass {
        final StorageTest.Pass trace=new StorageTest.Pass();
        long initialFaults,faults,omitted,total;
        double rate() { return (SIZE-1)*1e9/trace.decode(); }
        boolean clean(int level) {
            return trace.n==SIZE && trace.decode()>0 && level>=0 && level<2 &&
                trace.thermalStart==level && trace.thermalEnd==level && faults==0;
        }
    }
    static int agree(Pass a,Pass b) {
        int count=0;
        for (int i=0;i<SIZE;i++) if (a.trace.ids[i]==b.trace.ids[i]) ++count;
        return count;
    }
    static String summary(Pass[] all) {
        for (Pass p:all) if (p==null || p.trace.n!=SIZE)
            return "Confronto 5B incerto · prove incomplete.";
        if (agree(all[0],all[3])!=SIZE || agree(all[1],all[2])!=SIZE ||
                all[1].omitted!=all[2].omitted || all[0].trace.ids[0]!=all[1].trace.ids[0])
            return "Confronto 5B incerto · controlla ripetibilità e primo token.";
        int level=all[0].trace.thermalStart,reverse=all[2].trace.thermalStart;
        boolean left=all[0].clean(level) && all[1].clean(level);
        boolean right=all[2].clean(reverse) && all[3].clean(reverse);
        if (!left && !right)
            return "Confronto 5B incerto · nessuna coppia pulita. Controlla fault e stato termico.";
        if (left!=right) {
            double f=all[left ? 0 : 3].rate(),g=all[left ? 1 : 2].rate();
            return String.format(Locale.ITALY,
                "Confronto 5B incerto · 1/2 coppie pulite. Solo ordine %s\nF %.2f · G %.2f tok/s · velocità di G su F %+.1f%%",
                left ? "F → G" : "G → F",f,g,100*(g/f-1));
        }
        if (level!=reverse) return "Confronto 5B incerto · stato termico diverso tra i due ordini.";
        double f=all[0].rate()+all[3].rate(),g=all[1].rate()+all[2].rate();
        int wins=(all[1].rate()>all[0].rate()?1:0)+(all[2].rate()>all[3].rate()?1:0);
        return String.format(Locale.ITALY,
                "Modello 5B · medie T2–T16\nF %.2f · G %.2f tok/s · velocità di G su F %+.1f%%\nG più rapida in %d/2 confronti. Un solo testo.",
                f/2,g/2,100*(g/f-1),wins);
    }
    static String sampleReport(long[] data,int initial,int end,boolean changed) {
        if (data==null || data.length!=20) throw new IllegalStateException("Campione incompleto");
        int valid=0,wins=0,orders=0;
        long f=0,g=0,skips=0,faults=0,error=0;
        boolean missing=false;
        for (int i=0;i<4;i++) {
            int k=5*i;
            if (data[k]<=0 || data[k+1]<=0 || data[k+3]<0 || data[k+3]>ROWS || data[k+4]<0 || data[k+4]>1000000)
                throw new IllegalStateException("Campione FFN non valido");
            skips+=data[k+3];
            error+=data[k+4];
            if (data[k+2]<0) missing=true;
            else faults+=data[k+2];
            if (changed || data[k+2]!=0 || initial<0 || initial>=2 || initial!=end) continue;
            f+=data[k];
            g+=data[k+1];
            if (data[k+1]<data[k]) wins++;
            orders|=(i==1 || i==2) ? 2 : 1;
            valid++;
        }
        String counts=String.format(Locale.ITALY,
            "Solo proiezione up · 36 livelli · 4 posizioni del prompt\nRighe saltate %.1f%% · errore L2 medio del prodotto %.2f%% · soglia verificata\nCoppie pulite %d/4 · term. %d → %d · fault %s",
            100.0*skips/(4*ROWS),error/40000.0,valid,initial,end,missing ? "n.d." : Long.toString(faults));
        if (changed) return counts+"\nVariazione termica durante la misura. Tempi isolati incerti.";
        if (valid<3 || orders!=3) return counts+"\nTempi isolati incerti.";
        return counts+String.format(Locale.ITALY,
                "\nTempo medio per posizione · F %.2f ms · G %.2f ms · G su F %+.1f%%\nG più rapida in %d/%d coppie. La velocità del modello si misura a parte.",
                (double)f/valid/1e6,(double)g/valid/1e6,100.0*((double)g/f-1),wins,valid);
    }
    private static void check(BooleanSupplier stop,IntSupplier thermal,IntSupplier memory,int reserve) {
        if (stop.getAsBoolean()) throw new IllegalStateException("Confronto interrotto");
        int heat=thermal.getAsInt(),ram=memory.getAsInt();
        if (heat>=2) throw new PressureGuard.Pause("Stato termico Android "+heat);
        if (ram<0) throw new PressureGuard.Pause("Margine RAM non disponibile");
        if (ram<reserve) throw new PressureGuard.Pause("Margine RAM "+ram+" MiB");
    }
    private static String mib(long kib) { return kib<0 ? "n.d." : Math.round(kib/1024.0)+" MiB"; }
    static String diagnostics(Pass[] all,long[] m,int ram,int heat) {
        String snapshot="\nPrima del rilascio · GGUF residente "+mib(m[14])+" · Q4 residente "+mib(m[15]);
        for (int i=0;i<all.length;i++) if (all[i]!=null && all[i].trace.n<SIZE) {
            String label=(ORDER[i]==5 ? "F" : "G")+" · "+(i+1)+"/"+ORDER.length;
            return snapshot+all[i].trace.partial(label,m,ram,heat);
        }
        return snapshot+"\nMargine RAM "+(ram<0?"n.d.":ram+" MiB");
    }
    static LayerTest.Result run(Engine e,int fd,Bpe bpe,File dir,String hash,BooleanSupplier stop,
            Consumer<String> progress,IntSupplier thermal,IntSupplier memory,Consumer<String> checkpoint)
            throws Exception {
        int[] prompt=bpe.prompt("Spiega perché il mare è salato.",true);
        int[] text=bpe.prompt("Il mare è salato perché i fiumi trasportano i sali minerali dalle rocce fino al mare. L’acqua evapora e i sali rimangono.",true);
        if (text.length-bpe.prompt("",true).length<SIZE || prompt.length<8 || prompt.length+SIZE-1>128)
            throw new IllegalStateException("Lunghezza della prova F/G");
        int[] target=Arrays.copyOfRange(text,3,3+SIZE);
        StringBuilder out=new StringBuilder("Shinkei Lab 0.30 · F / G · Fast · CPU 5 thread · cache 128\n"+
            "F Q4 denso · G Q4 a soglia su 36 livelli\n"+
            "Una sola apertura · stessi ingressi · 4 × 16 token. Tempi da T2 a T16. Esclusi avvio, conversione e prompt.\n");
        Pass[] all=new Pass[ORDER.length];
        try {
            check(stop,thermal,memory,768);
            progress.accept("Apertura F / G");
            e.openGateTest(fd);
            boolean cached=LocalWeights.attach(e,dir,hash,stop,s->{
                check(stop,thermal,memory,384);
                progress.accept(s);
            },6);
            e.useThreads(5);
            out.append("\nCache Q4 ").append(cached ? "riusata" : "creata").append(" · 886,5 MiB\n");
            checkpoint.accept(out.toString());
            check(stop,thermal,memory,768);
            progress.accept("Impulsi · raccolta degli ingressi");
            int[] start={-1};
            boolean[] changed={false};
            long[] sample=e.gateSample(prompt,(pos,count)->{
                check(stop,thermal,memory,384);
                if (pos==1) start[0]=thermal.getAsInt();
                else if (pos>1 && thermal.getAsInt()!=start[0]) changed[0]=true;
                progress.accept(pos==0 ? "Impulsi · riscaldamento" : "Impulsi · proiezione up · "+pos+"/"+count);
                return true;
            });
            out.append("\n").append(sampleReport(sample,start[0],thermal.getAsInt(),changed[0])).append("\n");
            checkpoint.accept(out.toString());
            for (int i=0;i<ORDER.length;i++) {
                int mode=ORDER[i];
                String phase=(mode==5 ? "F" : "G")+" · "+(i+1)+"/"+ORDER.length;
                check(stop,thermal,memory,768);
                Pass p=all[i]=new Pass();
                p.trace.thermalStart=thermal.getAsInt();
                progress.accept(phase+" · Generazione");
                p.trace.begin=System.nanoTime();
                e.gateReplay(prompt,target,mode,(id,step)->{
                    if (stop.getAsBoolean()) return false;
                    if (id<0) return true;
                    long[] counters=e.fastCounters();
                    if (p.trace.n==0) p.initialFaults=counters[0];
                    p.trace.add(id,System.nanoTime(),counters);
                    return true;
                });
                long[] m=e.fastCounters();
                p.trace.thermalEnd=thermal.getAsInt();
                p.faults=p.initialFaults<0 || m[0]<p.initialFaults ? -1 : m[0]-p.initialFaults;
                p.omitted=m[19];
                p.total=m[21];
                if (p.trace.n!=SIZE || p.trace.decode()<=0 || stop.getAsBoolean())
                    throw new IllegalStateException("Confronto interrotto");
                if ((mode==6 && (p.total!=(SIZE-1)*ROWS || p.omitted<=0 || p.omitted>p.total)) ||
                        (mode==5 && (p.total!=0 || p.omitted!=0)))
                    throw new IllegalStateException("Conteggi FFN incompleti");
                out.append(String.format(Locale.ITALY,"\n%s · %.2f tok/s · term. %d → %d · fault %s",
                    phase,p.rate(),p.trace.thermalStart,p.trace.thermalEnd,p.faults<0 ? "n.d." : Long.toString(p.faults)));
                if (mode==6) out.append(String.format(Locale.ITALY," · righe up saltate %.1f%%",100.0*p.omitted/p.total));
                checkpoint.accept(out.toString());
            }
            String brief=summary(all);
            out.append("\n\n").append(brief);
            out.append("\nPrime scelte uguali tra F e G · ").append(agree(all[0],all[1]))
                .append("/16 e ").append(agree(all[3],all[2])).append("/16\nGli ingressi fissati servono a confrontare i tempi. La prova non valuta la qualità di una risposta libera.");
            return new LayerTest.Result(brief,out.toString());
        } catch (PressureGuard.Pause pause) {
            if (e.ready(5)) checkpoint.accept(out+diagnostics(all,e.counters(),memory.getAsInt(),thermal.getAsInt()));
            throw pause;
        } finally { e.close(); }
    }
    private GateTest() {}
}
