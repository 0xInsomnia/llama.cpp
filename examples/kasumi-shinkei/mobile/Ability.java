package it.kasumi.shinkei;

import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/** Fixed Fast tasks with independent state. No chat turns or custom instructions. */
final class Ability {
    private static final String[][] TASKS={
        {"Calcolo","Quanto fa 17 × 8? Rispondi solo col numero.","136"},
        {"Logica","Tutti i torni sono macchine. Alcune macchine sono rosse. È certo che esista un tornio rosso? Rispondi solo sì o no.","no"},
        {"Lettura","Marta posa il calibro sul banco e mette il righello nel cassetto. Cosa c’è nel cassetto? Scrivi solo il nome dell’oggetto.","righello"},
        {"Deduzione","Ada è più alta di Bea. Bea è più alta di Lia. Chi è la più bassa? Solo il nome.","Lia"},
        {"Officina","Una lastra da 100 mm viene tagliata in 4 pezzi uguali con 3 tagli. Ogni taglio consuma 2 mm. Quanti mm misura un pezzo? Solo il numero.","23,5"},
        {"Istruzioni","Scrivi la seconda parola in maiuscolo senza aggiungere altro. Le parole sono verde, rame, blu.","RAME"}
    };
    static boolean correct(int i,String raw) {
        String s=raw.trim().replaceFirst("[.!]$","").trim();
        if (i==2) s=s.replaceFirst("(?iu)^il\\s+","");
        if (i==4) s=s.replace('.',',');
        if (i==5) return s.equals(TASKS[i][2]);
        return s.equalsIgnoreCase(TASKS[i][2]);
    }
    static boolean run(Engine engine,Bpe bpe,boolean free,BooleanSupplier stop,
                       Consumer<String> progress,Consumer<String> display,StringBuilder report) {
        report.append("\nFast · ").append(free ? "Libera" : "Originale")
            .append(" · 6 domande separate\nControllo di risposta e formato. Nessuna domanda della chat.");
        int hits=0;
        for (int i=0;i<TASKS.length;i++) {
            if (stop.getAsBoolean()) return false;
            String[] task=TASKS[i];
            progress.accept("Capacità · "+(i+1)+" / 6 · "+task[0]);
            Conversation.Turn turn=new Conversation().begin(bpe,task[1],true,free ? Conversation.FREE : "");
            final int limit=24;
            boolean[] interrupted={false};
            engine.run(turn.prompt,limit,false,(id,pos)->{
                if (stop.getAsBoolean()) { interrupted[0]=true; return false; }
                if (id>=0) turn.accept(id);
                return true;
            });
            if (interrupted[0] || stop.getAsBoolean()) return false;
            String answer=turn.answer();
            boolean pass=turn.count<limit && correct(i,answer);
            if (pass) hits++;
            report.append("\n\n").append(i+1).append(" · ").append(task[0])
                .append(pass ? " · OK" : " · da verificare").append("\n").append(task[1])
                .append("\nRisposta · ").append(answer.isEmpty() ? "—" : answer)
                .append(turn.count>=limit ? " [limite raggiunto]" : "")
                .append("\nAttesa · ").append(task[2]);
            display.accept(report.toString());
        }
        report.append("\n\nRisposte conformi · ").append(hits)
            .append("/6\nIl punteggio include il formato. Vale solo per queste sei domande.");
        return true;
    }
    private Ability() {}
}
