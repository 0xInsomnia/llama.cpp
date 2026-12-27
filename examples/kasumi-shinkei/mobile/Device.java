package it.kasumi.shinkei;

import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Debug;
import android.os.PowerManager;
import java.util.Locale;

final class Device {
    private static final String[] LEVELS={"normale","lieve","moderato","alto","critico","emergenza","arresto"};

    static String sample(Context context) {
        String battery="n.d.", thermal="n.d.", mem="n.d.";
        try {
            Intent i=context.registerReceiver(null,new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
            if (i!=null && i.hasExtra(BatteryManager.EXTRA_TEMPERATURE)) {
                battery=String.format(Locale.ITALY,"%.1f °C",i.getIntExtra(BatteryManager.EXTRA_TEMPERATURE,0)/10.0);
            }
        } catch (RuntimeException ignored) {}
        if (Build.VERSION.SDK_INT>=29) {
            try {
                int level=context.getSystemService(PowerManager.class).getCurrentThermalStatus();
                if (level>=0 && level<LEVELS.length) thermal=LEVELS[level];
            } catch (RuntimeException ignored) {}
        }
        try {
            ActivityManager.MemoryInfo info=new ActivityManager.MemoryInfo();
            context.getSystemService(ActivityManager.class).getMemoryInfo(info);
            mem=String.format(Locale.ITALY,"RAM app %.0f MiB (PSS) · disponibili %.2f GiB",
                              Debug.getPss()/1024.0,info.availMem/1073741824.0);
        } catch (RuntimeException ignored) {}
        return "Batteria "+battery+" · Stato termico "+thermal+"\n"+mem;
    }

    private Device() {}
}
