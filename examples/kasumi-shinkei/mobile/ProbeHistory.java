package it.kasumi.shinkei;

import android.app.ActivityManager;
import android.app.ApplicationExitInfo;
import android.content.Context;
import android.os.Build;

/** Only category, relative age and status. No system traces, user content or paths. */
final class ProbeHistory {
    static String read(Context context) {
        if (Build.VERSION.SDK_INT<30) return "Cronologia non disponibile su questa versione di Android.";
        try { return recent(context); }
        catch (RuntimeException | LinkageError e) { return "Cronologia non disponibile."; }
    }
    private static String recent(Context context) {
        StringBuilder text=new StringBuilder();
        long now=System.currentTimeMillis();
        int n=0;
        for (ApplicationExitInfo exit:context.getSystemService(ActivityManager.class)
                .getHistoricalProcessExitReasons(null,0,20)) {
            long age=now-exit.getTimestamp();
            if (age<0 || age>48*3600000L) continue;
            String name=exit.getProcessName(),app=context.getPackageName();
            if (!app.equals(name) && !(app+":probe").equals(name)) continue;
            String cause;
            switch (exit.getReason()) {
                case ApplicationExitInfo.REASON_CRASH_NATIVE: cause="crash nativo"; break;
                case ApplicationExitInfo.REASON_CRASH: cause="crash applicazione"; break;
                case ApplicationExitInfo.REASON_LOW_MEMORY: cause="memoria insufficiente"; break;
                case ApplicationExitInfo.REASON_ANR: cause="nessuna risposta"; break;
                case ApplicationExitInfo.REASON_SIGNALED: cause="segnale"; break;
                case ApplicationExitInfo.REASON_INITIALIZATION_FAILURE: cause="avvio non riuscito"; break;
                default: continue;
            }
            if (n++>0) text.append("\n");
            text.append(app.equals(name) ? "App" : "Laboratorio").append(" · ").append(age/60000)
                .append(" min fa · ").append(cause).append(" · stato ").append(exit.getStatus());
            if (n==5) break;
        }
        return n==0 ? "Nessuna chiusura anomala registrata." : text.toString();
    }
    private ProbeHistory() {}
}
