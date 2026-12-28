package it.kasumi.shinkei;

import java.io.FileInputStream;

public class CheckAbility {
    static void expect(boolean ok) { if (!ok) throw new AssertionError(); }
    public static void main(String[] args) throws Exception {
        expect(Ability.correct(0,"136.") && !Ability.correct(0,"136 o 130"));
        expect(Ability.correct(1,"No!") && !Ability.correct(1,"sì"));
        expect(Ability.correct(2,"Il righello") && !Ability.correct(2,"calibro"));
        expect(Ability.correct(3,"Lia.") && Ability.correct(4,"23.5"));
        expect(Ability.correct(5,"RAME") && !Ability.correct(5,"rame"));
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        try (Engine e=new Engine()) {
            e.open(0,5,false,512);
            expect(!Ability.run(e,tokenizer,true,()->true,x->{},x->{},new StringBuilder()));
            StringBuilder report=new StringBuilder();
            expect(Ability.run(e,tokenizer,args.length>1,()->false,System.out::println,x->{},report));
            System.out.println(report);
            expect(report.toString().contains("/6\n"));
        }
        System.out.println("PASS: fixed Italian questions, scoring and interruption");
    }
}
