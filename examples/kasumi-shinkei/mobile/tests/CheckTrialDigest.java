package it.kasumi.shinkei;
import java.nio.ByteBuffer;
import java.security.MessageDigest;

public final class CheckTrialDigest {
    public static void main(String[] args) throws Exception {
        long now=1000000000L;
        if (!TrialDigest.recent(now-86400000L,now) || TrialDigest.recent(now-86400001L,now) ||
                TrialDigest.recent(now+1,now) || TrialDigest.recent(0,now)) throw new AssertionError();
        int[] sample=new int[128];
        ByteBuffer data=ByteBuffer.allocate(512);
        for (int i=0;i<128;i++) { sample[i]=151000+i; data.putInt(sample[i]); }
        String base=TrialDigest.prefixes(sample);
        String digest=Parts.hex(MessageDigest.getInstance("SHA-256").digest(data.array()));
        if (!TrialDigest.full(base).equals(digest) || TrialDigest.common(base,base)!=128 ||
            TrialDigest.common(null,base)!=-1 || TrialDigest.common(base,"")!=-1)
            throw new AssertionError();
        for (int i=0;i<128;i++) {
            sample[i]++;
            if (TrialDigest.common(base,TrialDigest.prefixes(sample))!=i) throw new AssertionError();
            sample[i]--;
        }
        System.out.println("PASS: fixed trial digest, all 128 divergence positions, missing and stale references");
    }
}
