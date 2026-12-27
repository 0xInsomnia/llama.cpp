package it.kasumi.shinkei;

import java.io.*;
import java.security.*;
import java.util.*;
import java.util.regex.*;

// Shared streaming logic for a seven-part import, private export and readback.
final class Parts {
    private static final Pattern NAME = Pattern.compile(".*\\.part0([1-7])(?:\\.bin)?$",Pattern.CASE_INSENSITIVE);
    interface Source { InputStream open() throws IOException; }
    interface Monitor { boolean update(long bytes); }

    static void add(Map<Integer,Source> parts, String name, Source src) throws IOException {
        Matcher match = NAME.matcher(name==null ? "" : name);
        if (!match.matches()) throw new IOException("Nome non riconosciuto · "+name);
        int sequence = Integer.parseInt(match.group(1));
        if (parts.put(sequence,src)!=null) throw new IOException("Parte duplicata · "+sequence);
    }

    static List<Source> ordered(Map<Integer,Source> parts) throws IOException {
        List<Source> inputs=new ArrayList<>();
        if (parts.size()!=7) throw new IOException("Seleziona insieme le 7 parti, dalla 01 alla 07.");
        for (int i=1;i<=7;i++) {
            if (parts.get(i)==null) throw new IOException("Parte mancante · "+i);
            inputs.add(parts.get(i));
        }
        return inputs;
    }

    // The caller owns the destination stream. A null destination verifies only.
    static void transfer(List<Source> inputs, OutputStream dest, long size, String expected, Monitor monitor)
            throws IOException, NoSuchAlgorithmException {
        MessageDigest hash=MessageDigest.getInstance("SHA-256");
        long total=0;
        byte[] buf=new byte[1024*1024];
        for (Source source:inputs) {
            try (InputStream input=source.open()) {
                if (input==null) throw new IOException("Impossibile leggere il file.");
                int n;
                while ((n=input.read(buf))!=-1) {
                    total+=n;
                    if (total>size) throw new IOException("Dimensione eccessiva.");
                    if (!monitor.update(total)) throw new InterruptedIOException("Annullato");
                    hash.update(buf,0,n);
                    if (dest!=null) dest.write(buf,0,n);
                }
            }
        }
        if (total!=size || !hex(hash.digest()).equals(expected))
            throw new IOException("Verifica fallita. Controlla il GGUF o le 7 parti.");
        if (dest!=null) dest.flush();
    }

    static String hex(byte[] digest) {
        StringBuilder out=new StringBuilder();
        for (byte b : digest) out.append(String.format(Locale.ROOT,"%02x",b&255));
        return out.toString();
    }
}
