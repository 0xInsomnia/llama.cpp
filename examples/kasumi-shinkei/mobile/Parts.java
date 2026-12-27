package it.kasumi.shinkei;

import java.io.*;
import java.security.*;
import java.util.*;
import java.util.regex.*;

// No Android dependencies. Only publish a complete file with the expected digest.
final class Parts {
    private static final Pattern NAME = Pattern.compile(".*\\.part0([1-7])(?:\\.bin)?$",Pattern.CASE_INSENSITIVE);
    interface Source { InputStream open() throws IOException; }
    interface Monitor { boolean update(long bytes); }

    static void add(Map<Integer,Source> parts, String name, Source src) throws IOException {
        Matcher match = NAME.matcher(name);
        if (!match.matches()) throw new IOException("Nome non riconosciuto · "+name);
        int sequence = Integer.parseInt(match.group(1));
        if (parts.put(sequence,src)!=null) throw new IOException("Parte duplicata · "+sequence);
    }

    static void copy(Map<Integer,Source> parts, File dest, long size, String expected, Monitor monitor)
            throws IOException, NoSuchAlgorithmException {
        if (parts.size()!=7) throw new IOException("Seleziona insieme le 7 parti, dalla 01 alla 07.");
        if (dest.getParentFile().getUsableSpace()<size)
            throw new IOException("Servono altri 3,71 GB liberi per riunire le parti.");
        File tmp=File.createTempFile("assembling-", ".tmp", dest.getParentFile());
        try {
            MessageDigest hash=MessageDigest.getInstance("SHA-256");
            long total=0;
            byte[] buf=new byte[1024*1024];
            try (FileOutputStream disk=new FileOutputStream(tmp)) {
                for (int i=1;i<=7;i++) {
                    try (InputStream input=parts.get(i).open()) {
                        if (input==null) throw new IOException("Parte illeggibile · "+i);
                        int n;
                        while ((n=input.read(buf))!=-1) {
                            total+=n;
                            if (total>size) throw new IOException("Dimensione eccessiva.");
                            hash.update(buf,0,n);
                            disk.write(buf,0,n);
                            if (!monitor.update(total)) throw new InterruptedIOException("Annullato");
                        }
                    }
                }
                if (total!=size || !hex(hash.digest()).equals(expected))
                    throw new IOException("Verifica fallita. Controlla i sette download.");
                disk.getFD().sync();
            }
            if (!tmp.renameTo(dest)) throw new IOException("Salvataggio non riuscito.");
        } finally { tmp.delete(); }
    }

    static String hex(byte[] digest) {
        StringBuilder out=new StringBuilder();
        for (byte b : digest) out.append(String.format(Locale.ROOT,"%02x",b&255));
        return out.toString();
    }
}
