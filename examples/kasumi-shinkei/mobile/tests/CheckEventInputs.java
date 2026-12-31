package it.kasumi.shinkei;

import java.io.FileInputStream;

/** Host-only sample prompts for check-events.cpp, using the Lab Think template. */
public final class CheckEventInputs {
    public static void main(String[] args) throws Exception {
        try (FileInputStream input=new FileInputStream(args[0])) {
            Bpe tokenizer=new Bpe(input);
            for (String text:args.length>1 ? java.util.Arrays.copyOfRange(args,1,args.length) : new String[]{"quanto fa 4+4",
                    "Spiega in italiano come funziona il mandrino di una fresatrice.",
                    "Scrivi un breve racconto su un gatto e un orologio."}) {
                for (int id:tokenizer.prompt(text,false)) System.out.print(id+" ");
                System.out.println();
            }
        }
    }
}
