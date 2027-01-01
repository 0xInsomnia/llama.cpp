package it.kasumi.shinkei;

import java.io.*;
import java.util.*;
import java.nio.file.Files;

/** Supply the pinned model on stdin. The temporary directory is private to the test. */
public final class CheckGateChat {
    static void require(boolean valid,String message) {
        if (!valid) throw new AssertionError(message);
    }
    static int[] reply(Engine e,int[] prompt,int expectedSkip) {
        int[] ids=new int[12],count={0};
        RunStats stats=new RunStats(e,new Policy(),5,()->0);
        int skip=e.fastChat(prompt,ids.length,true,0,(id,step)->{
            if (id>=0) {
                ids[count[0]++]=id;
                if (count[0]==3) e.useThreads(4);
                if (count[0]==9) e.useThreads(5);
            }
            return true;
        });
        require(skip==expectedSkip && count[0]==12,"prefix or early EOS");
        long[] m=e.counters();
        if (e.pulseProfile()==6) {
            require(m[18]==11 && m[21]==11*36*9728 && m[19]>0 && m[19]<m[21],"events");
            require(stats.finish().contains("Righe FFN"),"report");
        } else require(m[18]==0 && m[19]==0 && m[21]==0,"stale profile");
        if (e.q4() && m[5]>=0) require(m[15]>0 && m[5]==m[14]+m[15],"mapping");
        return ids;
    }
    public static void main(String[] args) throws Exception {
        File dir=Files.createTempDirectory("gate-check").toFile();
        String hash=args[1];
        File cache=LocalWeights.cache(dir,hash,true),tmp=new File(cache.getPath()+".partial");
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        int[] prompt=tokenizer.prompt("Write a Python function for binary search and explain each step in detail.",true);
        try (Engine e=new Engine()) {
            require(!LocalWeights.cache(dir,hash).equals(cache),"names");
            e.openWide(0,5,1024);
            boolean[] stop={false};
            try {
                LocalWeights.attach(e,dir,hash,()->stop[0],s->{if (s.endsWith("%")) stop[0]=true;},5);
                throw new AssertionError("ignored cancellation");
            } catch (RuntimeException expected) { require(stop[0],"missing callback"); }
            require(!cache.exists() && !tmp.exists() && !e.q4(),"partial cache");
            Files.write(tmp.toPath(),new byte[]{1,2});
            e.openWide(0,5,1024);
            int[] percent={-1};
            require(!LocalWeights.attach(e,dir,hash,()->false,s->{
                if (s.endsWith("%")) {
                    int n=Integer.parseInt(s.substring(s.lastIndexOf(' ')+1,s.length()-1));
                    require(n>percent[0] && n<=100,"progress");
                    percent[0]=n;
                }
            },5),"fresh");
            require(percent[0]==100 && cache.length()==LocalWeights.Q4_PAYLOAD+32 && !tmp.exists(),"size");
            require(e.q4() && e.pulseProfile()==5 && !e.cached(),"F");
            int[] dense=reply(e,prompt,0);
            e.openWide(0,5,1024);
            require(LocalWeights.attach(e,dir,hash,()->false,s->{},6),"shared cache");
            int[] sparse=reply(e,prompt,0);
            require(dense[0]==sparse[0],"T1");
            int[] next=Arrays.copyOf(prompt,prompt.length+sparse.length+3);
            System.arraycopy(sparse,0,next,prompt.length,sparse.length);
            reply(e,next,prompt.length+sparse.length-1);
            e.fastChat(prompt,16,false,0,(id,step)->id<0 || e.fastCounters()[18]<3);
            require(Arrays.equals(sparse,reply(e,prompt,0)),"cancel/reset");
            for (int p:new int[]{0,5,6}) {
                e.openWide(0,5,1024);
                if (p!=0) require(LocalWeights.attach(e,dir,hash,()->false,s->{},p),"reuse");
                StringBuilder report=new StringBuilder("Profile "+(p==0 ? "A" : p==5 ? "F" : "G"));
                require(Ability.run(e,tokenizer,false,()->false,s->{},s->{},report),"free responses");
                System.out.println(report);
            }
            e.openWide(0,5,1024);
            require(!e.q4() && e.pulseProfile()==0 && e.fastCounters()[18]==0,"restore A");
            try (RandomAccessFile file=new RandomAccessFile(cache,"rw")) {
                file.seek(12345);
                int v=file.read();
                file.seek(12345);
                file.write(v^0x55);
            }
            stop[0]=false;
            try {
                LocalWeights.attach(e,dir,hash,()->stop[0],s->{if (s.startsWith("Conversione")) stop[0]=true;},6);
                throw new AssertionError("corrupt cache accepted");
            } catch (InterruptedIOException expected) {}
            require(!tmp.exists() && !e.q4(),"cleanup");
        } finally {
            Files.deleteIfExists(tmp.toPath());
            Files.deleteIfExists(cache.toPath());
            Files.delete(dir.toPath());
        }
        System.out.println("PASS gate profiles, creation, integrity, progress, reuse, cancellation and free responses");
    }
}
