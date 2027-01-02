package it.kasumi.shinkei;
import static java.nio.charset.StandardCharsets.UTF_8;
import java.nio.file.*;
final class CheckPromptProfile {
    static void require(boolean good){if(!good)throw new AssertionError();}
    public static void main(String[] args)throws Exception{
        String base=new String(Files.readAllBytes(Paths.get(args[0],"kasumi-it.txt")),UTF_8).trim();
        String scene=new String(Files.readAllBytes(Paths.get(args[0],"scena-it.txt")),UTF_8).trim();
        PromptProfile p=new PromptProfile(base,scene,null);
        require(base.length()<=PromptProfile.BASE_MAX && new String(p.bytes(),UTF_8).equals(base));
        p.apply(base,true,"Luogo · officina");
        String active=new String(p.bytes(),UTF_8);
        require(active.startsWith(base+"\n"+scene) && active.endsWith("Luogo · officina"));
        p.apply("Voce personalizzata",false,"dettaglio privato");
        require(new String(p.bytes(),UTF_8).equals("Voce personalizzata"));
        for(String invalid:new String[]{"   ",new String(new char[1801]).replace('\0','x')}){
            try{p.apply(invalid,true,"");throw new AssertionError();}catch(IllegalArgumentException ok){}
        }
        try{p.apply(base,true,new String(new char[421]).replace('\0','a'));throw new AssertionError();}catch(IllegalArgumentException ok){}
        require(p.base().equals("Voce personalizzata") && !p.acting());
        p.apply(p.base(),true,"scena");
        p.newChat();
        require(!p.acting() && p.notes().isEmpty() && p.base().equals("Voce personalizzata"));
        require(new PromptProfile(base,scene,p.base()).base().equals(p.base()));
        System.out.println("PASS UTF-8, edit, invalid input, scoped notes and reset");
    }
}
