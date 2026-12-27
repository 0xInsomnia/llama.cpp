package it.kasumi.shinkei;

import java.io.*;
import java.util.*;

public final class CheckParts {
    private static void reject(Map<Integer,Parts.Source> parts,File out,long length,String hash,boolean cancel)
            throws Exception {
        try {
            Parts.copy(parts,out,length,hash,n->!cancel);
            throw new AssertionError("Unexpected success");
        } catch (IOException expected) {
            if (out.exists()) throw new AssertionError("Published a bad file");
            System.out.println(expected.getMessage());
        }
    }

    public static void main(String[] args) throws Exception {
        File dest=new File(args[0]).getAbsoluteFile();
        if (dest.exists()) throw new IOException("Output exists");
        Map<Integer,Parts.Source> parts=new HashMap<>();
        for (int i=1;i<=7;i++) {
            Parts.add(parts,"test.part0"+i,()->new ByteArrayInputStream(new byte[]{1}));
        }
        reject(parts,dest,7,"invalid",true);
        reject(parts,dest,7,"invalid",false);
        reject(parts,dest,8,"invalid",false);
        parts.remove(1);
        reject(parts,dest,7,"invalid",false);
        parts.clear();
        long length=0;
        for (int i=args.length-1;i>=2;i--) {
            File file=new File(args[i]);
            length+=file.length();
            Parts.add(parts,file.getName(),()->new FileInputStream(file));
        }
        Parts.copy(parts,dest,length,args[1],n->true);
        System.out.println("PASS "+dest.length());
    }
}
