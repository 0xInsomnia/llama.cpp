package it.kasumi.shinkei;

import java.util.ArrayDeque;
import static java.nio.charset.StandardCharsets.UTF_8;

/** UI thread owns the transcript. The decoder receives aligned UTF-8 fields. */
final class RecentTurns {
    private final ArrayDeque<String[]> pairs=new ArrayDeque<>();
    void clear(){pairs.clear();}
    void add(String user,String assistant){
        user=user.replace('\0',' ');
        assistant=assistant.replace('\0',' ');
        if(user.trim().isEmpty() || assistant.trim().isEmpty())return;
        if(pairs.size()==16)pairs.removeFirst();
        pairs.addLast(new String[]{user,assistant});
    }
    byte[] column(int which){
        StringBuilder out=new StringBuilder();
        for(String[] pair:pairs){
            if(out.length()!=0)out.append('\0');
            out.append(pair[which]);
        }
        return out.toString().getBytes(UTF_8);
    }
    String display(String current){
        StringBuilder text=new StringBuilder();
        for(String[] pair:pairs)
            text.append("Tu   /   ").append(pair[0]).append("\n\nKasumi   /   ").append(pair[1]).append("\n\n");
        return text.append("Tu   /   ").append(current).toString();
    }
}
