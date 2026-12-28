package it.kasumi.shinkei;

import java.io.*;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicInteger;

// Redirect stdin from the model. Exercise the same Java/JNI path as Android.
public final class CheckLocalWeights {
    private static void expect(boolean ok) {
        if (!ok) throw new AssertionError();
    }

    private static int[] trial(Engine e,int[] prompt,int limit) {
        int[] ids=new int[limit], n={0};
        e.trial(prompt,limit,false,(id,step)->{
            if (id>=0) ids[n[0]++]=id;
            return true;
        });
        expect(n[0]==limit);
        long[] end=e.counters();
        expect(end[6]==4*((prompt.length-1)/4) && end[3]==limit);
        if (end[5]>=0) {
            if (e.cached()) expect(end[15]>0 && end[5]==end[14]+end[15]);
            else expect(end[15]<0 && end[5]==end[14]);
        }
        return ids;
    }

    private static void fresh(Engine e) {
        e.open(0,5,false,512);
        expect(!e.cached() && !e.headOnly());
    }

    public static void main(String[] args) throws Exception {
        File dir=Files.createTempDirectory("shinkei-profile").toFile();
        String hash=args[1];
        File cache=LocalWeights.cache(dir,hash);
        File tmp=new File(cache.getPath()+".partial");
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        int[] prompt=tokenizer.prompt("quanto fa 4+4",false);
        try (Engine e=new Engine()) {
            fresh(e);
            int[] a=trial(e,prompt,128);
            System.out.println("Original profile "+TrialDigest.of(a));
            fresh(e);
            AtomicInteger calls=new AtomicInteger();
            try {
                LocalWeights.attach(e,dir,hash,()->calls.incrementAndGet()>=3,s->{});
                throw new AssertionError("Cancellation ignored");
            } catch (InterruptedIOException expected) {}
            expect(!tmp.exists() && !cache.exists() && !e.cached());
            Files.write(tmp.toPath(),new byte[]{0,1});
            expect(!LocalWeights.attach(e,dir,hash,()->false,System.out::println));
            expect(e.cached() && cache.length()==LocalWeights.PAYLOAD+32 && !tmp.exists());
            e.warmUp(prompt,(id,step)->true);
            int[] b=trial(e,prompt,128);
            System.out.println("INT8 profile "+TrialDigest.of(b));
            int first=0;
            while (first<128 && a[first]==b[first]) first++;
            System.out.println("Matching prefix "+first+"/128");
            fresh(e);
            e.setHeadOnly(true);
            expect(LocalWeights.attach(e,dir,hash,()->false,System.out::println));
            expect(e.headOnly() && e.backend().contains("solo uscita"));
            int[] c=trial(e,prompt,128);
            long rss=e.counters()[15];
            expect(rss<380L*1024);
            first=0;
            while (first<128 && a[first]==c[first]) first++;
            System.out.println("Output-only profile "+TrialDigest.of(c)+" prefix "+first+"/128 RSS KiB "+rss);
            expect(Arrays.equals(Arrays.copyOf(c,32),trial(e,prompt,32)));
            fresh(e);
            expect(LocalWeights.attach(e,dir,hash,()->false,System.out::println));
            expect(Arrays.equals(Arrays.copyOf(b,32),trial(e,prompt,32)));
            e.run(prompt,3,false,(id,step)->true);
            int[] more=Arrays.copyOf(prompt,prompt.length+4);
            System.arraycopy(b,0,more,prompt.length,4);
            expect(e.run(more,1,true,(id,step)->true)==prompt.length+2);
            e.run(prompt,4,false,(id,step)->false);
            expect(e.run(prompt,1,true,(id,step)->true)==0);
            fresh(e);
            try (RandomAccessFile file=new RandomAccessFile(cache,"rw")) {
                file.seek(123456);
                int v=file.read();
                file.seek(123456);
                file.write(v^0x55);
            }
            expect(!LocalWeights.attach(e,dir,hash,()->false,System.out::println));
            expect(Arrays.equals(Arrays.copyOf(b,32),trial(e,prompt,32)));
            fresh(e);
            try (RandomAccessFile file=new RandomAccessFile(cache,"rw")) { file.setLength(99); }
            expect(!LocalWeights.attach(e,dir,hash,()->false,System.out::println));
            expect(Arrays.equals(Arrays.copyOf(b,32),trial(e,prompt,32)));
            fresh(e);
            expect(Arrays.equals(Arrays.copyOf(a,32),trial(e,prompt,32)));
            System.out.println("PASS: isolated A/B/C, cache reuse, checksum, truncation, abort, chat prefix and restore");
        } finally {
            Files.deleteIfExists(tmp.toPath());
            Files.deleteIfExists(cache.toPath());
            Files.deleteIfExists(dir.toPath());
        }
    }
}
