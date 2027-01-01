package it.kasumi.shinkei;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.security.*;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/** All calls serialized on Main's worker. Only the derived tensors live here. */
final class LocalWeights {
    static final long PAYLOAD=495176640L;
    static final long Q4_PAYLOAD=929525760L;
    static final int TRAILER=32;

    static File cache(File dir,String hash) { return cache(dir,hash,false); }
    static File cache(File dir,String hash,boolean q4) {
        if (!hash.matches("[a-f0-9]{64}")) throw new IllegalArgumentException("Identità GGUF non valida");
        return new File(dir,(q4 ? "q4k-v1-" : "int8-v1-")+hash+".bin");
    }

    private static byte[] digest(File file,boolean check,BooleanSupplier stop,long size)
            throws IOException,GeneralSecurityException {
        MessageDigest sha=MessageDigest.getInstance("SHA-256");
        try (DataInputStream data=new DataInputStream(new BufferedInputStream(new FileInputStream(file)))) {
            byte[] slab=new byte[262144];
            for (long left=size;left>0;) {
                if (stop.getAsBoolean()) throw new InterruptedIOException("Verifica della cache interrotta");
                int n=(int)Math.min(left,slab.length);
                data.readFully(slab,0,n);
                sha.update(slab,0,n);
                left-=n;
            }
            byte[] result=sha.digest();
            if (check) {
                byte[] expected=new byte[TRAILER];
                data.readFully(expected);
                if (!MessageDigest.isEqual(expected,result)) return null;
            }
            return data.read()==-1 ? result : null;
        }
    }

    static boolean attach(Engine engine,File dir,String hash,BooleanSupplier stop,Consumer<String> status)
            throws IOException,GeneralSecurityException {
        return attach(engine,dir,hash,stop,status,0);
    }

    static boolean attach(Engine engine,File dir,String hash,BooleanSupplier stop,Consumer<String> status,int profile)
            throws IOException,GeneralSecurityException {
        if (profile!=0 && profile!=5 && profile!=6) throw new IllegalArgumentException("Profilo cache");
        boolean q4=profile!=0;
        long size=q4 ? Q4_PAYLOAD : PAYLOAD;
        String name=q4 ? "Q4" : "INT8";
        File target=cache(dir,hash,q4);
        File tmp=new File(dir,target.getName()+".partial");
        Files.deleteIfExists(tmp.toPath());
        status.accept("Verifica della cache "+name+"…");
        boolean valid=target.length()==size+TRAILER && digest(target,true,stop,size)!=null;
        if (!valid) {
            Files.deleteIfExists(target.toPath());
            if (dir.getUsableSpace()<size+(64L<<20))
                throw new IOException("Servono "+(q4 ? 951 : 537)+" MiB liberi per "+name+". Puoi usare A.");
            if (!tmp.createNewFile()) throw new IOException("Cache "+name+" occupata");
            try {
                status.accept("Conversione locale "+name+" · solo al primo utilizzo…");
                if (stop.getAsBoolean()) throw new InterruptedIOException();
                if (q4) {
                    engine.buildQ4(tmp,(done,total)->{
                        status.accept("Conversione Q4 · "+done+"%");
                        return !stop.getAsBoolean();
                    });
                    status.accept("Verifica finale della cache Q4…");
                } else engine.buildCache(tmp);
                if (tmp.length()!=size) throw new IOException("Conversione "+name+" incompleta");
                byte[] sum=digest(tmp,false,stop,size);
                if (sum==null) throw new IOException("Dimensione "+name+" errata");
                try (FileOutputStream stream=new FileOutputStream(tmp,true)) {
                    stream.write(sum);
                    stream.getFD().sync();
                }
                if (stop.getAsBoolean()) throw new InterruptedIOException();
                Files.move(tmp.toPath(),target.toPath(),StandardCopyOption.ATOMIC_MOVE);
            } finally { Files.deleteIfExists(tmp.toPath()); }
        }
        if (stop.getAsBoolean()) throw new InterruptedIOException();
        if (q4) engine.attachQ4(target,profile);
        else engine.attachCache(target);
        return valid;
    }

    private LocalWeights() {}
}
