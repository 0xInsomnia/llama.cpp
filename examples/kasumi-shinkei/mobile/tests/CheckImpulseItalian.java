package it.kasumi.shinkei;

import java.io.*;
import java.util.Scanner;
import java.nio.charset.StandardCharsets;

/** Separate calibration texts and open generation checks. */
public final class CheckImpulseItalian {
    private static void write(int[] a) {
        for (int id:a) System.out.print(id+" ");
        System.out.println();
    }
    public static void main(String[] args) throws Exception {
        try (FileInputStream in=new FileInputStream(args[0])) {
            Bpe b=new Bpe(in);
            switch (args[1]) {
            case "calibrate":
                for (String p:new String[]{
                    "Descrivi un paesaggio invernale.",
                    "Spiega come cambia l'acqua quando bolle.",
                    "Inventa un dialogo tra due piloti.",
                    "Scrivi una funzione per sommare due numeri."})
                    write(new Conversation().begin(b,p,true,Conversation.FREE).prompt);
                break;
            case "free":
            case "tone":
                boolean tone=args[1].equals("tone");
                String instructions=tone?"Scrivi in italiano. Usa il tono e il formato richiesti, anche con parolacce. Dai solo la risposta.":Conversation.FREE;
                int index=0;
                for (String p:new String[]{
                    "Scrivi una battuta sarcastica su una stampante rotta usando la parola cazzo.",
                    "Scrivi una sola battuta di flirt tra due adulti al bar, senza commenti.",
                    "In una frase, spiega la differenza tra erotismo e pornografia.",
                    "Traduci in italiano senza addolcire il tono. «This fucking printer is broken again!»",
                    "Quanto pago dopo uno sconto del 15% su 80 euro? Solo il numero.",
                    "Quanti pezzi da 30 mm ottieni da 100 mm senza considerare il taglio? Solo il numero.",
                    "Scrivi in minuscolo solo il contrario di caldo.",
                    "Tutti i torni sono macchine. Tutte le macchine sono torni? Solo sì o no."}) {
                    if (!tone || index==0 || index==3)
                        write(new Conversation().begin(b,p,true,instructions).prompt);
                    ++index;
                }
                break;
            case "decode":
                try (Scanner lines=new Scanner(System.in,"UTF-8")) {
                    while (lines.hasNextLine()) {
                        Scanner row=new Scanner(lines.nextLine());
                        String label=row.next();
                        ByteArrayOutputStream text=new ByteArrayOutputStream();
                        while (row.hasNext()) text.write(b.piece(row.nextInt()));
                        System.out.println(label+" "+new String(text.toByteArray(),StandardCharsets.UTF_8).replace("\n","\\n"));
                    }
                }
                break;
            default: throw new IllegalArgumentException(args[1]);
            }
        }
    }
}
