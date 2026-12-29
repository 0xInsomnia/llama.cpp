package it.kasumi.shinkei;

import it.kasumi.shinkei.LayerTest.Battery;
import java.util.Locale;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.function.Supplier;

/** A single fixed CPU generation supplies all input vectors. The driver
 * and full-matrix replays never touch the conversation or the sampler. */
final class AcceleratorTest {
    private static String fmt(String pattern,Object... args) {
        return String.format(Locale.ITALY,pattern,args);
    }

    // Prefer actual counter deltas. Only integrate current when the entire
    // window has usable discharging samples without large sampling gaps.
    static final class Meter {
        Battery first,middle,last;
        long time;
        int points=0;
        double mJ=0;
        boolean unplugged=true,usable=true;
        static boolean valid(Battery b) {
            return b!=null && b.uA<0 && b.uA>=-20000000 && b.mV>0 && b.mV<=10000;
        }
        void add(long at,Battery b,boolean midpoint) {
            if (points==0) first=b;
            if (midpoint) middle=b;
            if (b==null) unplugged=false;
            if (!valid(b)) usable=false;
            if (points>0 && usable) {
                long dt=at-time;
                if (dt<=0 || dt>3000000000L) usable=false;
                else mJ+=(-last.uA*(double)last.mV-b.uA*(double)b.mV)*0.5*dt*1e-15;
            }
            last=b; time=at; points++;
        }
        String report() {
            if (!unplugged) return "n.d. · stato di scarica non confermato";
            String counter=LayerTest.energy(first,middle,last);
            if (!counter.equals("n.d.")) return counter;
            if (!usable || points<5 || !(mJ>0)) return "n.d. · letture insufficienti o discontinue";
            return fmt("circa %.0f mJ/token · stima da corrente e tensione, %d letture",mJ/32,points);
        }
    }

    static void check(BooleanSupplier stop) {
        if (stop.getAsBoolean()) throw new IllegalStateException("Interrotto per pausa, temperatura o memoria");
    }

    private static String probe(Engine engine,BooleanSupplier stop,Consumer<String> progress,StringBuilder out) {
        String[] names={"FC INT8","FC UINT8","Conv 1×1 INT8","Conv 1×1 UINT8"};
        StringBuilder passed=new StringBuilder();
        boolean small=false,complete=false;
        for (boolean full:new boolean[]{false,true}) {
            String shape=full ? "2.560 × 9.728" : "128 × 256";
            out.append("\n\nenn · ").append(shape);
            for (int i=0;i<names.length;i++) {
                check(stop);
                progress.accept("enn · "+shape+" · "+names[i]);
                String result=engine.accelerator(i,full);
                check(stop);
                out.append("\n").append(names[i]).append(" · ").append(result);
                if (result.startsWith("N/D")) return result;
                if (result.startsWith("OK ")) {
                    if (full) {
                        if (complete) passed.append(", ");
                        passed.append(names[i]); complete=true;
                    } else small=true;
                }
                // A failed driver or a missed deadline should not cause a
                // chain of stalled calls. The independent CPU lab can proceed.
                if (result.matches("(?s)ERRORE .*codice NNAPI (10|11|12|13|14)"))
                    return (complete ? "Verificati sulla matrice intera · "+passed+"\n" : "")+
                        "Prove enn sospese · "+result;
            }
        }
        if (complete) return "enn verificato sulla matrice intera · "+passed;
        return small ? "enn verificato solo sul campione piccolo" : "Nessuna esecuzione enn validata";
    }

    static LayerTest.Result run(Engine engine,int fd,Bpe bpe,BooleanSupplier stop,
                                Consumer<String> progress,Supplier<Battery> battery) {
        try {
            check(stop);
            int[] prompt=bpe.prompt("quanto fa 4+4",false);
            progress.accept("Apertura · CPU a 5 thread");
            engine.open(fd,5,false,512,true);
            engine.preferFast(false);
            engine.useThreads(5);
            check(stop);
            engine.warmUp(prompt,(id,pos)->!stop.getAsBoolean());
            check(stop);
            Meter meter=new Meter();
            int[] count={0};
            long start=System.nanoTime();
            meter.add(start,battery.get(),false);
            engine.trial(prompt,32,true,(id,pos)->{
                if (id>=0 && ++count[0]%4==0) progress.accept("Raccolta · "+count[0]+"/32");
                long now=System.nanoTime();
                boolean mid=id>=0 && count[0]==16;
                if (count[0]<32 && (mid || now-meter.time>=400000000L))
                    meter.add(now,battery.get(),mid);
                return !stop.getAsBoolean();
            });
            long end=System.nanoTime();
            meter.add(end,battery.get(),false);
            check(stop);
            if (count[0]!=32) throw new IllegalStateException("Mancano campioni");
            StringBuilder report=new StringBuilder("Shinkei Lab 0.13 · Test enn · INT8 e impulsi\n")
                .append(fmt("CPU · 5 thread · A originale · LoRA spento · 32 token in %.2f s\n",(end-start)/1e9))
                .append("Energia telefono · ").append(meter.report())
                .append("\nSolo generazione CPU con prompt e raccolta. Prove successive escluse.")
                .append("\nNNAPI · ").append(Engine.devices())
                .append("\nSelezione esclusiva di enn. Un esito OK verifica il driver, senza identificare il circuito fisico.")
                .append("\nLivello 18 · T8, T16, T24, T32 · una scala per tensore")
                .append("\nMediane di 12 esecuzioni su ingressi già quantizzati. Tempo enn fino al ritorno del driver. Delta massimo ammesso di 1 codice rispetto alla CPU.");
            String status=probe(engine,stop,progress,report);
            report.append("\n").append(status);
            StringBuilder summary=new StringBuilder("Test enn · INT8 e impulsi\n").append(status)
                .append("\n\nCPU · 5 thread · ms per proiezione\nLivello · Q6 / INT8 / gruppi riordinati");
            report.append("\n\nCPU · matrici intere 2.560 × 9.728 · scale per blocco")
                .append("\nOrdine da T8 e T16. Misure su T24 e T32 · 6 esecuzioni per metodo e numero di thread.")
                .append("\nTempi in ms · Q6_K / INT8 denso / gruppi riordinati");
            for (int level:new int[]{3,18,36}) {
                check(stop);
                progress.accept("Matrice completa · livello "+level);
                double[] r=engine.fullMatrix(level-1);
                check(stop);
                if (r==null || r.length!=11 || r[10]!=389120)
                    throw new IllegalStateException("Verifica FFN incompleta");
                for (double v:r) if (!Double.isFinite(v) || v<0) throw new IllegalStateException("Misura FFN non valida");
                summary.append(fmt("\n%02d · %.2f / %.2f / %.2f",level,r[3],r[4],r[5]));
                report.append(fmt("\n\nLivello %02d · gruppi saltati %.3f%% → %.3f%%",level,r[6],r[7]))
                    .append(fmt("\n1 thread · %.3f / %.3f / %.3f",r[0],r[1],r[2]))
                    .append(fmt("\n5 thread · %.3f / %.3f / %.3f",r[3],r[4],r[5]))
                    .append(fmt("\nSomme INT8 uguali · %,d/389.120 · L2 da Q6_K %.3f%%",(int)r[10],r[8]))
                    .append(fmt("\nPreparazione CPU esclusa · %.1f ms",r[9]));
            }
            summary.append("\n\nEnergia telefono · ").append(meter.report());
            report.append("\n\nPer confrontare enn usa la riga CPU con gli stessi dati. Le prove a blocchi usano scale e campioni diversi. I tempi riguardano operazioni isolate.");
            return new LayerTest.Result(summary.toString(),report.toString());
        } finally { engine.close(); }
    }
    private AcceleratorTest() {}
}
