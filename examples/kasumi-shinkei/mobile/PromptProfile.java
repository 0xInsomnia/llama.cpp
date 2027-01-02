package it.kasumi.shinkei;

import static java.nio.charset.StandardCharsets.UTF_8;

/** Preferences hold only an explicit override. Scene notes are session-local. */
final class PromptProfile {
    static final int BASE_MAX=1800, NOTES_MAX=420;
    final String original,scene;
    private String base,notes="";
    private boolean acting;

    PromptProfile(String original,String scene,String saved){
        this.original=original.trim();
        this.scene=scene.trim();
        base=saved==null || saved.trim().isEmpty()?this.original:saved.trim();
    }
    void apply(String text,boolean active,String memo){
        text=text.trim();
        memo=memo.trim();
        if(text.isEmpty() || text.length()>BASE_MAX)
            throw new IllegalArgumentException("Il prompt richiede da 1 a "+BASE_MAX+" caratteri.");
        if(memo.length()>NOTES_MAX)
            throw new IllegalArgumentException("Le note superano "+NOTES_MAX+" caratteri.");
        base=text;
        acting=active;
        notes=memo;
    }
    void newChat(){acting=false;notes="";}
    String base(){return base;}
    String notes(){return notes;}
    boolean acting(){return acting;}
    byte[] bytes(){
        String s=base;
        if(acting){
            s+="\n"+scene;
            if(!notes.isEmpty())s+="\nNote della scena. "+notes;
        }
        return s.getBytes(UTF_8);
    }
}
