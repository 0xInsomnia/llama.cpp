package it.kasumi.shinkei;

import java.io.FileInputStream;

/** Public Fast fixtures. All modes see the same preceding tokens. */
public final class CheckPulseInputs {
    public static void main(String[] args) throws Exception {
        Bpe b=new Bpe(new FileInputStream(args[0]));
        for (String[] pair:new String[][]{
            {"Come si misura un diametro col calibro?", "Pulisci i becchi e il pezzo, azzera il calibro e appoggia i becchi esterni sul cilindro. Controlla che la misura sia presa perpendicolarmente all’asse del pezzo."},
            {"Scrivi un racconto sul mare.", "La prima volta che vidi il mare era novembre. La spiaggia era deserta e la luce del faro attraversava la nebbia con un ritmo lento e regolare."},
            {"Spiega come calcolare il prezzo dopo uno sconto del 15% su 80 euro.", "Calcola prima il valore dello sconto moltiplicando 80 per 0,15. Il risultato è 12 euro. Sottrai quindi 12 euro dal prezzo iniziale di 80 euro."},
            {"Come si prepara una frittata?", "Rompi le uova in una ciotola, aggiungi un pizzico di sale e sbattile con una forchetta. Scalda una padella antiaderente con poco olio e versa il composto."},
            {"Come si scrive una funzione Python che inverte una lista?", "Puoi usare lo slicing con passo negativo. Ecco un esempio.\n\n```python\ndef inverti(elementi):\n    return elementi[::-1]\n```\nLa funzione restituisce una nuova lista."},
            {"Perché la Luna cambia forma?", "La Luna riflette la luce del Sole. Mentre orbita attorno alla Terra, vediamo una frazione diversa della sua metà illuminata. Questo fenomeno produce le fasi lunari."}
        }) {
            Conversation.Turn turn=new Conversation().begin(b,pair[0],true,Conversation.FREE);
            int[] reply=b.prompt(pair[1],true);
            if (reply.length-b.prompt("",true).length<32) throw new AssertionError(pair[0]);
            for (int id:turn.prompt) System.out.print(id+" ");
            System.out.print("|");
            for (int i=3;i<35;i++) System.out.print(" "+reply[i]);
            System.out.println();
        }
    }
}
