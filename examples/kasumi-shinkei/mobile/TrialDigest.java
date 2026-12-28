package it.kasumi.shinkei;

import java.nio.ByteBuffer;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

final class TrialDigest {
    // Only the fixed public benchmark, never conversation tokens.
    private static final int N=128, WIDTH=64;
    static String prefixes(int[] sequence) {
        if (sequence.length!=N) throw new IllegalArgumentException();
        ByteBuffer data=ByteBuffer.allocate(4*N);
        StringBuilder result=new StringBuilder(WIDTH*N);
        final char[] hex="0123456789abcdef".toCharArray();
        try {
            MessageDigest hash=MessageDigest.getInstance("SHA-256");
            for (int id:sequence) {
                data.putInt(id);
                hash.update(data.array(),0,data.position());
                for (byte b:hash.digest()) result.append(hex[(b&255)>>>4]).append(hex[b&15]);
            }
        } catch (NoSuchAlgorithmException impossible) { throw new AssertionError(impossible); }
        return result.toString();
    }

    static String of(int[] sequence) { return full(prefixes(sequence)); }

    static String full(String history) { return history.substring((N-1)*WIDTH); }

    static int common(String a,String b) {
        if (a==null || b==null || a.length()!=N*WIDTH || b.length()!=N*WIDTH) return -1;
        for (int i=0;i<N;i++) if (!a.regionMatches(i*WIDTH,b,i*WIDTH,WIDTH)) return i;
        return N;
    }

    static boolean recent(long then,long now) {
        return then>0 && then<=now && now-then<=86400000L;
    }

    private TrialDigest() {}
}
