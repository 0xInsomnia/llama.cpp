package it.kasumi.shinkei;

import java.io.*;

/** Host bridge to the existing six Fast tasks, tokenizer and exact answer checks. */
public final class CheckLayoutAbility {
    public static void main(String[] args) throws Exception {
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        java.lang.reflect.Field field=Ability.class.getDeclaredField("TASKS");
        field.setAccessible(true);
        String[][] tasks=(String[][])field.get(null);
        if (tasks.length!=6) throw new AssertionError("fixture changed");
        if (args.length==1) {
            for (String[] row:tasks) {
                for (int id:new Conversation().begin(tokenizer,row[1],true).prompt) System.out.print(id+" ");
                System.out.println();
            }
            return;
        }
        try (BufferedReader in=new BufferedReader(new InputStreamReader(new FileInputStream(args[1]),"UTF-8"))) {
            if (!"task,mode,ids".equals(in.readLine())) throw new AssertionError("header");
            System.out.println("task,mode,pass,answer");
            for (int i=0;i<tasks.length;i++) for (String mode:new String[]{"A","D6","D8"}) {
                String[] row=in.readLine().split(",",-1);
                if (Integer.parseInt(row[0])!=i+1 || !row[1].equals(mode)) throw new AssertionError("grid");
                Conversation.Turn turn=new Conversation().begin(tokenizer,tasks[i][1],true);
                if (!row[2].isEmpty()) for (String id:row[2].split(" ")) turn.accept(Integer.parseInt(id));
                String answer=turn.answer();
                boolean ok=turn.count<24 && Ability.correct(i,answer);
                System.out.println((i+1)+","+mode+","+(ok?1:0)+",\""+answer.replace("\"","\"\"")+"\"");
            }
            if (in.readLine()!=null) throw new AssertionError("extra answers");
        }
    }
}
