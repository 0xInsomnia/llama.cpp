package it.kasumi.shinkei;

import java.io.*;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.Arrays;

public final class CheckStorage {
    static void require(boolean valid) { if (!valid) throw new AssertionError(); }
    static StorageTest.Pass pass(int ms) {
        StorageTest.Pass p=new StorageTest.Pass();
        long[] counters=new long[16];
        for (int i=0;i<16;i++) p.add(i,1000000L*(i+1)*ms,counters);
        p.end=p.last;
        return p;
    }
    static void decisions() {
        StorageTest.Pass[] p={pass(500),pass(300),pass(320),pass(510)};
        require(StorageTest.summary(p).contains("Copia privata più rapida"));
        require(StorageTest.summary(new StorageTest.Pass[]{p[1],p[0],p[3],p[2]}).contains("Documento più rapido"));
        require(StorageTest.summary(new StorageTest.Pass[]{p[0],p[3]}).contains("Solo documento"));
        p[2].thermalEnd=2;
        require(StorageTest.summary(p).contains("incerto"));
        p[2]=pass(495);
        require(StorageTest.summary(p).contains("Nessun vantaggio"));
        p[2].ids[3]=90;
        require(StorageTest.summary(p).contains("diverse"));
        p[2]=new StorageTest.Pass();
        require(StorageTest.summary(p).contains("incomplete"));
        StorageTest.Pass slow=pass(450);
        require(slow.slow==15 && pass(449).slow==0);
        require(!StorageTest.wins(pass(449),pass(450)));
    }
    static void copies() throws Exception {
        File dir=Files.createTempDirectory("mirror-test").toFile();
        byte[] raw=new byte[1048583];
        String sha=Parts.hex(MessageDigest.getInstance("SHA-256").digest(raw));
        Parts.Source input=()->new ByteArrayInputStream(raw);
        File tmp=ModelCopy.staging(dir), dest=ModelCopy.target(dir);
        try {
            boolean[] stop={false};
            try {
                ModelCopy.prepare(dir,input,raw.length,sha,()->stop[0],s->stop[0]=true);
                throw new AssertionError();
            } catch (InterruptedIOException expected) { require(!dest.exists() && !tmp.exists()); }
            try {
                ModelCopy.prepare(dir,input,raw.length,"bad",()->false,s->{});
                throw new AssertionError();
            } catch (IOException expected) { require(!dest.exists() && !tmp.exists()); }
            require(ModelCopy.prepare(dir,input,raw.length,sha,()->false,s->{}));
            require(Arrays.equals(raw,Files.readAllBytes(dest.toPath())));
            require(!ModelCopy.prepare(dir,()->{throw new AssertionError();},raw.length,sha,()->false,s->{}));
            raw[0]=1;
            Files.write(dest.toPath(),raw);
            try {
                ModelCopy.verify(dir,raw.length,sha,()->false,s->{});
                throw new AssertionError();
            } catch (IOException expected) { require(dest.exists()); }
            require(tmp.createNewFile());
            ModelCopy.remove(dir);
            require(!tmp.exists() && !dest.exists());
        } finally { ModelCopy.remove(dir); Files.delete(dir.toPath()); }
    }
    // Optional JNI run: java ... CheckStorage vocab.bin <document.gguf 3<copy.gguf
    public static void main(String[] args) throws Exception {
        decisions(); copies();
        System.out.println("PASS storage decisions, cancellation, reuse, corruption and cleanup");
        if (args.length==0) return;
        try (Engine e=new Engine()) {
            Bpe bpe=new Bpe(new FileInputStream(args[0]));
            int[] checkpoints={0};
            LayerTest.Result result=StorageTest.run(e,0,3,bpe,()->false,System.out::println,
                ()->0,()->2048,s->checkpoints[0]++);
            System.out.println(result.full);
            require(checkpoints[0]==4 && result.summary.contains("4 × 16 token identici"));
            require(!e.ready(5));
            System.out.println("PASS four JNI runs with distinct descriptors");
        }
    }
}
