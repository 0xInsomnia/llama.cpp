package it.kasumi.shinkei;

import java.util.Locale;

/** D/E/E/D with shared input IDs. Each row covers 32 post-prompt predictions. */
final class PulseTrial {
    private final long[][] rows=new long[4][];
    private final boolean[] clean=new boolean[4];
    private final StringBuilder log=new StringBuilder("Shinkei 0.36 · Qwen3.5 4B · 5 thread\n32 passi per prova · stessi token in ingresso\n");
    private int count=0;
    static String label(int phase){
        if(phase==0)return "Riscaldamento";
        return phase+"/4 · "+(phase==1 || phase==4?"Denso":"Impulsi");
    }
    void add(long[] row,int before,int after){
        if(count>=4 || row==null || row.length!=10 || row[3]!=32 || row[0]<0 || row[1]<=0 ||
           row[4]<0 || row[4]>32L*31*9216 || row[5]<0 || row[5]>31 || row[6]<0 || row[6]>32 ||
           row[7]<0 || row[7]>32 || row[8]<0 || row[8]>248320L*row[7] || (row[8]==0)!=(row[7]==0))
            throw new IllegalStateException("Misura incompleta");
        boolean events=count==1||count==2;
        if(!events && (row[4]!=0 || row[5]!=0 || row[6]!=32 || row[7]!=0))
            throw new IllegalStateException("Riferimento denso non riproducibile");
        if(events && (row[5]==0 || row[4]==0))
            throw new IllegalStateException("Impulsi non attivi");
        if(count==2 && (rows[1][4]!=row[4] || rows[1][5]!=row[5] || rows[1][6]!=row[6] ||
            rows[1][7]!=row[7] || rows[1][8]!=row[8]))
            throw new IllegalStateException("Risultati impulsi non riproducibili");
        rows[count]=row.clone();
        clean[count]=before==0 && after==0 && row[2]==0;
        log.append(String.format(Locale.ITALY,
            "\n%s · %.2f tok/s · primo %.2f s\nTermico %d → %d · fault generazione %d · totali %d%s\n",
            label(count+1),32e6/row[1],row[0]/1e6,before,after,row[2],row[9],clean[count]?"":" · esclusa"));
        if(events)log.append(String.format(Locale.ITALY,
            "%d/31 livelli · %.2f%% righe up saltate · scelte uguali %d/32\nVocabolario selettivo %d/32 passi · %.2f%% righe saltate\n",
            row[5],100.*row[4]/(32.*32*9216),row[6],row[7],100.*row[8]/(32.*248320)));
        count++;
    }
    String report(){
        if(count!=4)return log+"\nProva parziale. Nessuna conclusione.";
        double a=100.*(rows[1][1]/(double)rows[0][1]-1);
        double b=100.*(rows[2][1]/(double)rows[3][1]-1);
        if(!clean[0]||!clean[1]||!clean[2]||!clean[3])
            return log+"\nConfronto incerto per fault o stato termico.";
        double total=100.*((rows[1][1]+rows[2][1])/(double)(rows[0][1]+rows[3][1])-1);
        double dense=0, events=0;
        boolean wholeClean=true;
        for(int i=0;i<4;i++){
            double us=rows[i][0]+(double)rows[i][1];
            if(i==1||i==2)events+=us;else dense+=us;
            if(rows[i][9]!=0)wholeClean=false;
        }
        String whole=wholeClean?String.format(Locale.ITALY,
            "Con attesa iniziale · media per prova\nDenso %.2f s · Impulsi %.2f s (%+.1f%%)",
            dense/2e6,events/2e6,100*(events/dense-1)):
            "Tempo con avvio incerto per fault o dati mancanti.";
        String result=a<0 && b<0?"Impulsi più rapidi in entrambi gli ordini.":a>0 && b>0?
            "Denso più rapido in entrambi gli ordini.":"Risultato variabile con l’ordine.";
        return log+String.format(Locale.ITALY,
            "\nDopo il primo token · impulsi rispetto al denso\n%+.1f%% e %+.1f%% · totale %+.1f%%\n%s\n\n%s\nUna sola sequenza. Non misura la qualità della chat.",a,b,total,result,whole);
    }
}
