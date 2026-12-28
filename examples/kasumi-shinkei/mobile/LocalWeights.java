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
    static final int TRAILER=32;

    static File cache(File dir,String hash) {
        if (!hash.matches("[a-f0-9]{64}")) throw new IllegalArgumentException("Identità GGUF non valida");
        return new File(dir,"int8-v1-"+hash+".bin");
    }

    private static byte[] digest(File file,boolean check,BooleanSupplier stop)
            throws IOException,GeneralSecurityException {
        MessageDigest sha=MessageDigest.getInstance("SHA-256");
        try (DataInputStream data=new DataInputStream(new BufferedInputStream(new FileInputStream(file)))) {
            byte[] slab=new byte[262144];
            for (long left=PAYLOAD;left>0;) {
                if (stop.getAsBoolean()) throw new InterruptedIOException("Verifica INT8 interrotta");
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
        File target=cache(dir,hash);
        File tmp=new File(dir,target.getName()+".partial");
        Files.deleteIfExists(tmp.toPath());
        status.accept("Verifica della cache INT8…");
        boolean valid=target.length()==PAYLOAD+TRAILER && digest(target,true,stop)!=null;
        if (!valid) {
            Files.deleteIfExists(target.toPath());
            if (dir.getUsableSpace()<PAYLOAD+(64L<<20))
                throw new IOException("Servono almeno 537 MiB liberi per INT8. Puoi usare gli originali.");
            if (!tmp.createNewFile()) throw new IOException("Cache INT8 occupata");
            try {
                status.accept("Conversione locale INT8 · solo al primo utilizzo…");
                if (stop.getAsBoolean()) throw new InterruptedIOException();
                engine.buildCache(tmp);
                if (tmp.length()!=PAYLOAD) throw new IOException("Conversione INT8 incompleta");
                byte[] sum=digest(tmp,false,stop);
                if (sum==null) throw new IOException("Dimensione INT8 errata");
                try (FileOutputStream stream=new FileOutputStream(tmp,true)) {
                    stream.write(sum);
                    stream.getFD().sync();
                }
                if (stop.getAsBoolean()) throw new InterruptedIOException();
                Files.move(tmp.toPath(),target.toPath(),StandardCopyOption.ATOMIC_MOVE);
            } finally { Files.deleteIfExists(tmp.toPath()); }
        }
        if (stop.getAsBoolean()) throw new InterruptedIOException();
        engine.attachCache(target);
        return valid;
    }

    private LocalWeights() {}
}
