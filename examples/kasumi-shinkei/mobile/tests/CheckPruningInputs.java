package it.kasumi.shinkei;

import java.io.FileInputStream;
import java.util.Arrays;

/** Fixed calibration, independent free prompts, then held-out prompt/target pairs. */
public final class CheckPruningInputs {
    private static void write(int[] ids) {
        for (int id : ids) System.out.print(id + " ");
    }
    public static void main(String[] args) throws Exception {
        try (FileInputStream input = new FileInputStream(args[0])) {
            Bpe b = new Bpe(input);
            for (String p : new String[]{
                "Conta da 1 a 30.",
                "Spiega perché le foglie cambiano colore in autunno.",
                "Una ruota compie 45 giri al minuto. Quanti giri compie in 8 minuti?",
                "Invent a story about a lighthouse that can hear voices.",
                "Scrivi una funzione Python che conta le vocali di una stringa."
            }) {
                write(b.prompt(p,false));
                System.out.println();
            }
            int[] blank = b.prompt("",true);
            for (String[] pair : new String[][]{
                {"Qual è la capitale del Portogallo?", "La capitale del Portogallo è Lisbona."},
                {"Quanto fa 17 per 6? Spiega.", "17 per 6 fa 102, perché 60 più 42 fa 102."},
                {"Traduci in inglese: Il libro è sul tavolo.", "The book is on the table."},
                {"Come si calcola l'area di un cerchio?", "L'area di un cerchio è il prodotto di pi greco per il quadrato del raggio."},
                {"Write Python code to reverse a list called items.", "reversed_items = items[::-1]"},
                {"Perché il ghiaccio galleggia?", "Il ghiaccio galleggia perché è meno denso dell'acqua liquida."}
            }) {
                write(b.prompt(pair[0],true));
                System.out.print("| ");
                // Extract just the ordinary text pieces, with no template tokens.
                int[] encoded = b.prompt(pair[1],true);
                int n = encoded.length - blank.length;
                int[] pieces = Arrays.copyOfRange(encoded, 3, 3+n);
                java.io.ByteArrayOutputStream bytes = new java.io.ByteArrayOutputStream();
                for (int id : pieces) bytes.write(b.piece(id));
                if (!bytes.toString("UTF-8").equals(pair[1])) throw new AssertionError("template");
                write(pieces);
                System.out.println();
            }
        }
    }
}
