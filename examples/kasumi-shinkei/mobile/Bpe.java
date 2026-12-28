package it.kasumi.shinkei;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.util.*;
import java.util.regex.*;

final class Bpe {
    private final int[] single = new int[256];
    private final byte[][] tokens;
    private final Map<Long, Integer> ranks = new HashMap<>(210000);
    private final int[] merged;
    private static final Pattern PIECES = Pattern.compile(
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+");

    Bpe(InputStream input) throws IOException {
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(input, 65536))) {
            tokens = new byte[in.readInt()][];
            for (int i=0; i<tokens.length; ++i) {
                byte[] b = new byte[in.readUnsignedShort()];
                in.readFully(b);
                tokens[i] = b;
                if (b.length == 1) single[b[0] & 255] = i;
            }
            merged = new int[in.readInt()];
            for (int i=0; i<merged.length; ++i) {
                ranks.put(key(in.readInt(), in.readInt()), i);
                merged[i] = in.readInt();
            }
        }
    }

    private static long key(int a, int b) { return ((long) a << 32) | b; }

    byte[] piece(int id) {
        if (id < 0 || id >= tokens.length) throw new IllegalArgumentException("Token non valido");
        return tokens[id];
    }

    int[] prompt(String text, boolean fast) {
        // Encode user text as ordinary pieces. Delimiters come from the template.
        ArrayList<Integer> ids = new ArrayList<>(Arrays.asList(151644, 872, 198));
        encode(text,ids);
        Collections.addAll(ids, 151645, 198, 151644, 77091, 198, 151667);
        if (fast) Collections.addAll(ids, 271, 151668, 271);
        else ids.add(198);
        return array(ids);
    }

    int[] system(String text) {
        if (text.isEmpty()) return new int[0];
        ArrayList<Integer> ids=new ArrayList<>();
        ids.add(151644);
        encode("system",ids);
        ids.add(198);
        encode(text,ids);
        Collections.addAll(ids,151645,198);
        return array(ids);
    }

    private void encode(String text,ArrayList<Integer> ids) {
        Matcher matcher = PIECES.matcher(Normalizer.normalize(text, Normalizer.Form.NFC));
        while (matcher.find()) {
            byte[] bytes = matcher.group().getBytes(StandardCharsets.UTF_8);
            int n = bytes.length;
            int[] word = new int[n];
            for (int i=0; i<n; ++i) word[i] = single[bytes[i] & 255];
            while (n > 1) {
                int best = Integer.MAX_VALUE, at = -1;
                for (int i=0; i<n-1; ++i) {
                    Integer rank = ranks.get(key(word[i], word[i+1]));
                    if (rank != null && rank < best) { best = rank; at = i; }
                }
                if (at < 0) break;
                word[at] = merged[best];
                System.arraycopy(word, at+2, word, at+1, n-at-2);
                --n;
            }
            for (int i=0; i<n; ++i) ids.add(word[i]);
        }
    }

    private static int[] array(ArrayList<Integer> ids) {
        int[] out = new int[ids.size()];
        for (int i=0; i<out.length; ++i) out[i] = ids.get(i);
        return out;
    }
}
