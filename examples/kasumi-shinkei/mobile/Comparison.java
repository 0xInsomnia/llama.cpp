package it.kasumi.shinkei;

import java.util.Arrays;
import java.util.Locale;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.function.IntSupplier;

/** One warm engine, four independent sequences, no chat or prompt logging. */
final class Comparison {
    static boolean allow(int level,int margin,int threads,boolean vulkan) {
        return !vulkan && threads>0 && threads<=8 && level>=0 && level<2 && margin>=1792;
    }

    static String result(long[] elapsed,long[] decode,double setup,int[] equal) {
        for (int i=0;i<4;i++) if (elapsed[i]<=0 || decode[i]<=0)
            return "Confronto incompleto";
        double a=decode[0]+(double)decode[3], b=decode[1]+(double)decode[2];
        double meanA=(elapsed[0]+(double)elapsed[3])/2e9;
        double meanB=(elapsed[1]+(double)elapsed[2])/2e9;
        String report=String.format(Locale.ITALY,
            "Confronto · 2 prove per modalità\nA · %.2f tok/s · media %.2f s\nB · %.2f tok/s · media %.2f s\n"+
            "Velocità B rispetto ad A · %+.1f%%\nPreparazione B esclusa · %.2f s\n"+
            "Scelte uguali ad A1 · B1 %d/32 · B2 %d/32 · A2 %d/32",
            62e9/a,meanA,62e9/b,meanB,100*(a/b-1),setup,equal[1],equal[2],equal[3]);
        if (equal[3]!=32) report+="\nAttenzione · riferimento non ripetibile";
        if (equal[1]!=32 || equal[2]!=32) report+="\nINT8 ha cambiato almeno una scelta";
        if ((decode[1]<decode[0])!=(decode[2]<decode[3]))
            report+="\nIl metodo più veloce cambia tra le due coppie";
        return report;
    }

    static boolean run(Engine engine,int[] prompt,int threads,int[] reference,
                       IntSupplier thermal,IntSupplier margin,IntSupplier events,
                       BooleanSupplier cancel,Consumer<String> status,Consumer<String> display,
                       StringBuilder report) {
        int initial=events.getAsInt(),level=thermal.getAsInt(),free=margin.getAsInt();
        if (cancel.getAsBoolean() || !allow(level,free,threads,!engine.backend().equals("CPU"))) {
            report.append("\n\nConfronto sospeso · CPU fissa, termico 0–1 e margine 1792 MiB richiesti")
                  .append("\nStato termico ").append(level).append(" · margine ").append(free).append(" MiB");
            return false;
        }
        long[] times=new long[4],decode=new long[4];
        int[] equal=new int[4];
        status.accept("Preparazione INT8…");
        try {
            long start=System.nanoTime();
            long bytes=engine.packMixed();
            double setup=(System.nanoTime()-start)/1e9;
            report.append(String.format(Locale.ITALY,
                "\n\nA · originale\nB · INT8 su uscita e 4 matrici interne\nPesi temporanei · %.1f MiB · %.2f s"+
                "\nStessi ingressi di A1 in tutte le prove",bytes/1048576.,setup));
            if (cancel.getAsBoolean() || events.getAsInt()!=initial) return false;
            // Match the A warm-up. Stop right after the first projection.
            // No replayed ID is consumed during this warm-up.
            status.accept("Riscaldamento INT8…");
            engine.compare(Arrays.copyOf(prompt,5),true,new int[32],(id,step)->id<0 && !cancel.getAsBoolean());
            for (int i=0;i<4;i++) {
                final int pass=i;
                boolean use8=i==1 || i==2;
                String name=new String[]{"A1","B1","B2","A2"}[i];
                int t=thermal.getAsInt();
                if (cancel.getAsBoolean() || events.getAsInt()!=initial || t<0 || t>=3 || margin.getAsInt()<768) {
                    report.append("\n\nSerie interrotta · temperatura, memoria o pausa");
                    return false;
                }
                RunStats run=new RunStats(engine,new Policy(),threads,thermal);
                run.monitor(margin,events,32,false);
                int[] firstDiff={0};
                Timing clock=new Timing();
                engine.compare(prompt,use8,i==0 ? null : reference,(id,step)->{
                    if (cancel.getAsBoolean() || events.getAsInt()!=initial) return false;
                    if (id>=0) {
                        int n=clock.count;
                        clock.token();
                        if (pass==0) reference[n]=id;
                        if (reference[n]==id) equal[pass]++;
                        else if (firstDiff[0]==0) firstDiff[0]=n+1;
                    }
                    run.step(id,step);
                    if (id>=0 && clock.count%8==0 && thermal.getAsInt()>=3) return false;
                    status.accept(name+" · "+(id<0 ? "lettura" : clock.count+" / 32 · "+clock.rate()));
                    return true;
                });
                report.append("\n\n").append(name).append(" · ").append(clock.summary())
                      .append("\n").append(run.finish());
                if (firstDiff[0]!=0) report.append("\nPrima scelta diversa a T").append(firstDiff[0]);
                display.accept(report.toString());
                if (clock.count!=32 || events.getAsInt()!=initial || cancel.getAsBoolean()) {
                    report.append("\nProva parziale · confronto escluso");
                    return false;
                }
                times[i]=clock.totalNanos();
                decode[i]=clock.decodeNanos();
            }
            report.append("\n\n").append(result(times,decode,setup,equal));
            return true;
        } catch (RuntimeException e) {
            report.append("\nConfronto interrotto · ").append(e.getMessage());
            return false;
        } finally {
            engine.releaseMixed();
            report.append("\nPesi INT8 rilasciati");
        }
    }

    private Comparison() {}
}
