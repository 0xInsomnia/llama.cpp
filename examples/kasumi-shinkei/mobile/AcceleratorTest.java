package it.kasumi.shinkei;

import it.kasumi.shinkei.LayerTest.Battery;
import java.util.Locale;
import java.util.Timer;
import java.util.TimerTask;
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
    static final class Meter implements AutoCloseable {
        private Timer timer;
        private boolean closed;
        private long longestGap,firstTime;
        private long minCurrent=Long.MAX_VALUE,maxCurrent=Long.MIN_VALUE;
        private int minVoltage=Integer.MAX_VALUE,maxVoltage=Integer.MIN_VALUE;
        private int invalid;
        Battery first,middle,last;
        long time;
        int points=0;
        double mJ=0;
        boolean unplugged=true,usable=true;
        static boolean valid(Battery b) {
            return b!=null && b.uA<0 && b.uA>=-20000000 && b.mV>0 && b.mV<=10000;
        }
        void add(long at,Battery b,boolean midpoint) {
            if (points==0) { first=b; firstTime=at; }
            if (midpoint) middle=b;
            if (b==null) unplugged=false;
            if (!valid(b)) { invalid++; usable=false; }
            else {
                minCurrent=Math.min(minCurrent,b.uA);
                maxCurrent=Math.max(maxCurrent,b.uA);
                minVoltage=Math.min(minVoltage,b.mV);
                maxVoltage=Math.max(maxVoltage,b.mV);
            }
            if (points>0) longestGap=Math.max(longestGap,at-time);
            if (points>0 && usable) {
                long dt=at-time;
                if (dt<=0 || dt>3000000000L) usable=false;
                else mJ+=(-last.uA*(double)last.mV-b.uA*(double)b.mV)*0.5*dt*1e-15;
            }
            last=b; time=at; points++;
        }
        // Long prompt processing and page faults may leave seconds
        // without any token callback. Keep sampling through those gaps.
        synchronized void start(Supplier<Battery> source) {
            if (timer!=null || closed) throw new IllegalStateException();
            sample(source,false);
            timer=new Timer("Shinkei-battery",true);
            timer.schedule(new TimerTask() {
                @Override public void run() { sample(source,false); }
            },600L,600L);
        }
        synchronized void sample(Supplier<Battery> source,boolean midpoint) {
            if (closed) return;
            Battery b;
            try { b=source.get(); } catch (RuntimeException unavailable) { b=null; }
            add(System.nanoTime(),b,midpoint);
        }
        @Override public synchronized void close() {
            closed=true;
            if (timer!=null) timer.cancel();
        }
        String diagnostics() {
            String text=fmt("%d letture · %d non valide · intervallo max %.2f s",points,invalid,longestGap/1e9);
            if (maxCurrent>=minCurrent)
                text+=fmt("\nValori grezzi Android · corrente %d…%d · tensione %d…%d mV",
                          minCurrent,maxCurrent,minVoltage,maxVoltage);
            return text;
        }
        String report() {
            if (!unplugged) return "n.d. · stato di scarica non confermato";
            double seconds=(time-firstTime)/1e9;
            String counter=LayerTest.energy(first,middle,last,seconds);
            if (!counter.equals("n.d.")) return counter;
            if (!usable || points<5 || !(mJ>0)) return "n.d. · letture insufficienti o discontinue";
            if (!LayerTest.plausible(mJ,seconds))
                return "n.d. · potenza fuori intervallo · scala del sensore da verificare";
            return fmt("circa %.0f mJ/token · stima da corrente e tensione, %d letture",mJ/32,points);
        }
    }

    static void check(BooleanSupplier stop) {
        if (stop.getAsBoolean()) throw new IllegalStateException("Interrotto per pausa, temperatura o memoria");
    }

    static final int SHORT=0,CPU=1,GRADUAL=2;
    private static final int[][] SIZES={{128,256},{256,512},{512,1024},{512,2048},{512,4096}};
    private static final String[] NAMES={"FC INT8","FC UINT8","Conv 1×1 INT8","Conv 1×1 UINT8"};

    private static String probe(Engine engine,BooleanSupplier stop,Consumer<String> progress,StringBuilder out,
                                int mode,Consumer<String> checkpoint) {
        final boolean gradual=mode==GRADUAL;
        boolean[] single={true,true,true,true},group={true,true};
        int small=0,passed=0,tried=0;
        String[] last={"—","—","—","—"};
        if (gradual) out.append("\nGraduale · solo FC · massimo 2 MiB di pesi per grafo.")
                .append("\nOgni chiamata usa 1 o 4 vettori. Tempo enn/CPU sotto 1 indica enn più veloce sul campione.");
        for (int[] size:SIZES) {
            if (gradual && !single[0] && !single[1]) break;
            String shape=fmt("%,d × %,d",size[0],size[1]);
            out.append("\n\nenn · ").append(shape);
            for (int i=0;i<(gradual ? 2 : 4);i++) {
                if (!single[i]) continue;
                for (int n=0;n<(gradual ? 2 : 1);n++) {
                    if (n==1 && !group[i]) continue;
                    int batch=n==0 ? 1 : 4;
                    String label=NAMES[i]+(gradual ? " · "+batch+(n==0 ? " vettore" : " vettori") : "");
                    check(stop);
                    progress.accept("enn · "+shape+" · "+label);
                    String result=engine.accelerator(i,size[0],size[1],batch);
                    tried++;
                    out.append("\n").append(label).append(" · ").append(result);
                    checkpoint.accept(out.toString());
                    check(stop);
                    if (result.startsWith("N/D")) return result;
                    if (result.startsWith("ERRORE") &&
                            (gradual || result.matches("(?s).*codice NNAPI (10|11|12|13|14)")))
                        return "Prove enn sospese · "+shape+" · "+label+" · "+result;
                    if (result.startsWith("OK ")) {
                        if (size[0]==128 && n==0) small++;
                        passed++;
                        if (gradual) last[i*2+n]=shape;
                    } else if (n==0) {
                        // Require a passing single-vector call at every preceding size.
                        single[i]=false;
                        break;
                    } else group[i]=false;
                }
            }
            if (!gradual) break;
        }
        if (!gradual) return "enn · campione piccolo · "+small+"/4 validati";
        return "Graduale · "+passed+"/"+tried+" prove validate"+
                "\nDimensione massima valida · 1 / 4 vettori"+
                "\nINT8 · "+last[0]+" / "+last[1]+"\nUINT8 · "+last[2]+" / "+last[3];
    }

    static LayerTest.Result run(Engine engine,int fd,Bpe bpe,BooleanSupplier stop,
                                Consumer<String> progress,Supplier<Battery> battery,int mode,
                                Consumer<String> checkpoint) {
        try {
            check(stop);
            if (mode<SHORT || mode>GRADUAL) throw new IllegalArgumentException("Modalità non valida");
            int[] prompt=bpe.prompt("quanto fa 4+4",false);
            progress.accept("Apertura · CPU a 5 thread");
            engine.open(fd,5,false,512,true);
            engine.preferFast(false);
            engine.useThreads(5);
            check(stop);
            progress.accept("Riscaldamento CPU");
            engine.warmUp(prompt,(id,pos)->!stop.getAsBoolean());
            check(stop);
            progress.accept("Raccolta · 0/32");
            Meter meter=new Meter();
            int[] count={0};
            long start,end;
            try (Meter active=meter) {
                active.start(battery);
                start=System.nanoTime();
                engine.trial(prompt,32,true,(id,pos)->{
                    if (id>=0 && ++count[0]%4==0) progress.accept("Raccolta · "+count[0]+"/32");
                    if (id>=0 && count[0]==16) active.sample(battery,true);
                    return !stop.getAsBoolean();
                });
                end=System.nanoTime();
                active.sample(battery,false);
            }
            check(stop);
            if (count[0]!=32) throw new IllegalStateException("Mancano campioni");
            StringBuilder report=new StringBuilder("Shinkei Lab 0.22 · Test impulsi · CPU / enn\n")
                .append(fmt("CPU · 5 thread · A originale · LoRA spento · 32 token in %.2f s\n",(end-start)/1e9))
                .append("Energia telefono · ").append(meter.report()).append("\n").append(meter.diagnostics())
                .append("\nSolo generazione CPU con prompt e raccolta. Prove successive escluse.");
            checkpoint.accept(report.toString());
            progress.accept("Estrazione matrici e rilascio del modello");
            engine.detachReplay();
            check(stop);
            if (engine.ready(5)) throw new IllegalStateException("Modello ancora in uso");
            report.append("\nGGUF rilasciato prima delle prove. Tre matrici in memoria.");
            checkpoint.accept(report.toString());
            StringBuilder summary=new StringBuilder("CPU · 5 thread · ms per proiezione\nLivello · Q6 / INT8 / tutti / attivi");
            report.append("\n\nCPU · matrici intere 2.560 × 9.728 · scale per blocco")
                .append("\nOrdine da T8 e T16. Misure su T24 e T32 · 8 esecuzioni per metodo e numero di thread.")
                .append("\nTempi in ms · Q6_K / INT8 denso / tutti / attivi")
                .append("\n«Tutti» elabora ogni gruppo. «Attivi» salta le quartine nulle se ce ne sono almeno 4 su 32 nel blocco.")
                .append("\nVariazione del tempo a 5 thread. Un valore negativo indica un risparmio.");
            for (int level:new int[]{3,18,36}) {
                check(stop);
                progress.accept("Matrice completa · livello "+level);
                double[] r=engine.fullMatrix(level-1);
                check(stop);
                if (r==null || r.length!=15 || r[10]!=389120 || r[13]>8 || r[14]>8 || r[4]<=0 || r[12]<=0)
                    throw new IllegalStateException("Verifica FFN incompleta");
                for (double v:r) if (!Double.isFinite(v) || v<0) throw new IllegalStateException("Misura FFN non valida");
                summary.append(fmt("\n%02d · %.3f / %.3f / %.3f / %.3f",level,r[3],r[4],r[12],r[5]));
                report.append(fmt("\n\nLivello %02d · gruppi nulli prima del riordino %.3f%% · saltati dopo %.3f%%",level,r[6],r[7]))
                    .append(fmt("\n1 thread · %.3f / %.3f / %.3f / %.3f",r[0],r[1],r[11],r[2]))
                    .append(fmt("\n5 thread · %.3f / %.3f / %.3f / %.3f",r[3],r[4],r[12],r[5]))
                    .append(fmt("\nAttivi rispetto a tutti · %+.1f%% · più rapido in %.0f/8",100*(r[5]/r[12]-1),r[13]))
                    .append(fmt("\nAttivi rispetto a INT8 denso · %+.1f%% · più rapido in %.0f/8",100*(r[5]/r[4]-1),r[14]))
                    .append(fmt("\nSomme INT8 uguali · %,d/389.120 · L2 da Q6_K %.3f%%",(int)r[10],r[8]))
                    .append(fmt("\nPreparazione CPU esclusa · %.1f ms",r[9]));
                checkpoint.accept(report.toString());
            }
            summary.append("\n«Tutti» e «Attivi» usano lo stesso ordine. Tempi più bassi sono migliori.");
            String status="Solo CPU · driver enn escluso";
            if (mode!=CPU) {
                check(stop);
                progress.accept("Elenco dispositivi NNAPI");
                report.append("\n\nNNAPI · ").append(Engine.devices())
                    .append("\nSolo enn · livello 18 · T8, T16, T24, T32 · una scala per tensore")
                    .append("\nMediane di 12 chiamate per configurazione. Delta massimo ammesso di 1 codice rispetto alla CPU.")
                    .append("\nConfronta enn con la riga CPU sugli stessi dati. Le misure a blocchi usano scale e campioni diversi.");
                checkpoint.accept(report.toString());
                status=probe(engine,stop,progress,report,mode,checkpoint);
            }
            report.append("\n").append(status);
            checkpoint.accept(report.toString());
            summary.insert(0,"Test isolato · 0.22\n"+status+"\n\n");
            summary.append("\n\nEnergia telefono · ").append(meter.report());
            return new LayerTest.Result(summary.toString(),report.toString());
        } finally { engine.close(); }
    }
    private AcceleratorTest() {}
}
