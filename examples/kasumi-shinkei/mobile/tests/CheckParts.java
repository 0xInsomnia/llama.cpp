package it.kasumi.shinkei;

import java.io.*;
import java.util.*;

public final class CheckParts {
    private static void reject(Map<Integer,Parts.Source> parts,long length,String hash,boolean cancel)
            throws Exception {
        try {
            Parts.transfer(Parts.ordered(parts),new ByteArrayOutputStream(),length,hash,n->!cancel);
            throw new AssertionError("Unexpected success");
        } catch (IOException expected) { System.out.println(expected.getMessage()); }
    }

    public static void main(String[] args) throws Exception {
        File dest=new File(args[0]).getAbsoluteFile();
        if (dest.exists()) throw new IOException("Output exists");
        Map<Integer,Parts.Source> parts=new HashMap<>();
        for (int i=1;i<=7;i++) {
            Parts.add(parts,"test.part0"+i,()->new ByteArrayInputStream(new byte[]{1}));
        }
        reject(parts,7,"invalid",true);
        reject(parts,7,"invalid",false);
        reject(parts,8,"invalid",false);
        reject(parts,6,"invalid",false);
        parts.remove(1);
        reject(parts,7,"invalid",false);
        parts.clear();
        long length=0;
        for (int i=args.length-1;i>=2;i--) {
            File file=new File(args[i]);
            length+=file.length();
            Parts.add(parts,file.getName(),()->new FileInputStream(file));
        }
        try (FileOutputStream stream=new FileOutputStream(dest)) {
            Parts.transfer(Parts.ordered(parts),stream,length,args[1],n->true);
            stream.getFD().sync();
        }
        List<Parts.Source> single=Collections.singletonList(()->new FileInputStream(dest));
        Parts.transfer(single,null,length,args[1],n->true);
        System.out.println("PASS "+dest.length());
    }
}
