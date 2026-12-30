package it.kasumi.shinkei;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.security.NoSuchAlgorithmException;
import java.util.Collections;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/** Private mirror of the pinned model. The original is never opened for writing. */
final class ModelCopy {
    static final long RESERVE=512L<<20;
    static File target(File dir) { return new File(dir,"gguf-mirror-v1.bin"); }
    static File staging(File dir) { return new File(dir,"gguf-mirror-v1.tmp"); }
    private static void guard(BooleanSupplier stop) throws InterruptedIOException {
        if (stop.getAsBoolean()) throw new InterruptedIOException("Copia o verifica interrotta");
    }
    private static Parts.Monitor meter(String label,long size,BooleanSupplier stop,Consumer<String> progress) {
        long[] last={-1};
        return n->{
            long percent=100*n/size;
            if (percent!=last[0]) { progress.accept(label+" · "+percent+"%"); last[0]=percent; }
            return !stop.getAsBoolean();
        };
    }
    private static void check(File file,long size,String hash,BooleanSupplier stop,Consumer<String> progress)
            throws IOException,NoSuchAlgorithmException {
        guard(stop);
        if (!file.isFile() || size<=0 || file.length()!=size)
            throw new IOException("Copia privata assente o incompleta. Usa il documento originale.");
        Parts.transfer(Collections.singletonList(()->new FileInputStream(file)),null,size,hash,
                meter("Verifica copia privata",size,stop,progress));
        guard(stop);
    }
    static synchronized void verify(File dir,long size,String hash,BooleanSupplier stop,Consumer<String> progress)
            throws IOException,NoSuchAlgorithmException {
        check(target(dir),size,hash,stop,progress);
    }
    static synchronized boolean prepare(File dir,Parts.Source source,long size,String hash,
                                        BooleanSupplier stop,Consumer<String> progress)
            throws IOException,NoSuchAlgorithmException {
        guard(stop);
        File tmp=staging(dir), dest=target(dir);
        Files.deleteIfExists(tmp.toPath());
        if (dest.exists()) {
            verify(dir,size,hash,stop,progress);
            return false;
        }
        if (size<=0 || dir.getUsableSpace()-RESERVE<size)
            throw new IOException("Spazio insufficiente per la copia. Scegli Solo documento.");
        if (!tmp.createNewFile()) throw new IOException("Copia privata occupata");
        try {
            // Validate the source during copying. Avoid a separate 3.7 GB input pass.
            try (FileOutputStream out=new FileOutputStream(tmp)) {
                Parts.transfer(Collections.singletonList(source),out,size,hash,meter("Copia locale",size,stop,progress));
                out.getFD().sync();
            }
            check(tmp,size,hash,stop,progress);
            Files.move(tmp.toPath(),dest.toPath(),StandardCopyOption.ATOMIC_MOVE);
            return true;
        } finally { Files.deleteIfExists(tmp.toPath()); }
    }
    static synchronized void remove(File dir) throws IOException {
        Files.deleteIfExists(staging(dir).toPath());
        Files.deleteIfExists(target(dir).toPath());
    }
    private ModelCopy() {}
}
