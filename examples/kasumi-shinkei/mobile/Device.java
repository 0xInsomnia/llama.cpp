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

    static PressureGuard protection(Context context) {
        return new PressureGuard(()->headroom(context),()->thermalLevel(context));
    }

    static String hardware(Context context) {
        String chip=Build.VERSION.SDK_INT>=31 ? Build.SOC_MODEL : Build.HARDWARE;
        String label=Build.MODEL+" · "+chip;
        try {
            ActivityManager.MemoryInfo info=new ActivityManager.MemoryInfo();
            context.getSystemService(ActivityManager.class).getMemoryInfo(info);
            return label+" · RAM Android "+info.totalMem/1048576+" MiB";
        } catch (RuntimeException ignored) { return label; }
    }

    static String sample(Context context) {
        String battery="n.d.", thermal="n.d.", mem="n.d.";
        try {
            Intent i=context.registerReceiver(null,new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
            if (i!=null && i.hasExtra(BatteryManager.EXTRA_TEMPERATURE)) {
                battery=String.format(Locale.ITALY,"%.1f °C",i.getIntExtra(BatteryManager.EXTRA_TEMPERATURE,0)/10.0);
            }
        } catch (RuntimeException ignored) {}
        int level=thermalLevel(context);
        if (level>=0 && level<LEVELS.length) thermal=LEVELS[level];
        try {
            ActivityManager.MemoryInfo info=new ActivityManager.MemoryInfo();
            context.getSystemService(ActivityManager.class).getMemoryInfo(info);
            mem=String.format(Locale.ITALY,"RAM app %.0f MiB (PSS) · disponibili %.2f GiB",
                              Debug.getPss()/1024.0,info.availMem/1073741824.0);
        } catch (RuntimeException ignored) {}
        return "Batteria "+battery+" · Stato termico "+thermal+"\n"+mem;
    }

    static LayerTest.Battery battery(Context context) {
        try {
            Intent i=context.registerReceiver(null,new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
            if (i==null || i.getIntExtra(BatteryManager.EXTRA_PLUGGED,-1)!=0 ||
                i.getIntExtra(BatteryManager.EXTRA_STATUS,-1)!=BatteryManager.BATTERY_STATUS_DISCHARGING) return null;
            BatteryManager manager=context.getSystemService(BatteryManager.class);
            if (manager==null) return null;
            long energy=-1,charge=-1,current=0;
            try { energy=manager.getLongProperty(BatteryManager.BATTERY_PROPERTY_ENERGY_COUNTER); }
            catch (RuntimeException ignored) {}
            try { charge=manager.getLongProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER); }
            catch (RuntimeException ignored) {}
            try { current=manager.getLongProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW); }
            catch (RuntimeException ignored) {}
            return new LayerTest.Battery(energy,charge,i.getIntExtra(BatteryManager.EXTRA_VOLTAGE,-1),current);
        } catch (RuntimeException ignored) { return null; }
    }

    // RAM above Android's low-memory threshold. Unknown inhibits hints.
    static int headroom(Context context) {
        try {
            ActivityManager.MemoryInfo info=new ActivityManager.MemoryInfo();
            context.getSystemService(ActivityManager.class).getMemoryInfo(info);
            return info.lowMemory ? 0 : (int)(Math.max(0L,info.availMem-info.threshold)/1048576L);
        } catch (RuntimeException ignored) { return -1; }
    }

    static int thermalLevel(Context context) {
        if (Build.VERSION.SDK_INT>=29) {
            try { return context.getSystemService(PowerManager.class).getCurrentThermalStatus(); }
            catch (RuntimeException ignored) {}
        }
        return -1;
    }

    // Best effort, read only. Many Android builds restrict these entries.
    static String clocks() {
        java.util.TreeSet<Integer> mhz=new java.util.TreeSet<>();
        for (int i=0;i<Math.min(16,Runtime.getRuntime().availableProcessors());i++) {
            String path="/sys/devices/system/cpu/cpu"+i+"/cpufreq/scaling_cur_freq";
            try (java.io.BufferedReader in=new java.io.BufferedReader(new java.io.FileReader(path))) {
                int value=Integer.parseInt(in.readLine().trim())/1000;
                if (value>0) mhz.add(value);
            } catch (java.io.IOException | RuntimeException ignored) {}
        }
        if (mhz.isEmpty()) return "Frequenze CPU n.d.";
        return "CPU · "+mhz.first()+(mhz.size()>1 ? "–"+mhz.last() : "")+" MHz (istantanea)";
    }

    private Device() {}
}
