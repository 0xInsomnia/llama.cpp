package it.kasumi.shinkei;

import java.util.function.IntSupplier;

/**
 * Worker-owned circuit breaker. Memory readings are estimates. Check between
 * GGML calls, not inside kernels. Never restart an interrupted decode.
 */
final class PressureGuard {
    static final class Pause extends IllegalStateException {
        Pause(String message) { super(message); }
    }
    private final IntSupplier memory,thermal;
    private long checked,last;
    private int emitted,slow;
    private String reason;

    PressureGuard(IntSupplier ramAboveThresholdMiB,IntSupplier thermalLevel) {
        memory=ramAboveThresholdMiB;
        thermal=thermalLevel;
    }
    private String system(int reserve) {
        int level=thermal.getAsInt();
        if (level>=2) return "Stato termico Android "+level;
        int mib=memory.getAsInt();
        if (mib>=0 && mib<reserve) return "Margine RAM "+mib+" MiB";
        return null;
    }
    void beforeOpen() {
        String problem=system(768);
        if (problem!=null) throw new Pause(problem);
    }
    void begin(long now) {
        checked=last=now;
        emitted=slow=0;
        reason=system(384);
        finish();
    }
    boolean step(int id,long now,Engine engine) {
        long dt=now-last;
        long faults=-1;
        if (id>=0 && emitted>0 && dt>=1200000000L) {
            long[] m=engine.fastCounters();
            if (m[11]>=0 && m[12]>=0) faults=m[11]+m[12];
        }
        return observe(id,now,faults);
    }
    boolean observe(int id,long now,long faults) {
        if (reason!=null) return false;
        long dt=now-last;
        last=now;
        if (now-checked>=750000000L) {
            checked=now;
            reason=system(384);
            if (reason!=null) return false;
        }
        // Exclude prompt and first token, where initial paging is expected.
        if (id<0 || ++emitted==1) return true;
        if (dt>=1200000000L && faults>=8192) slow++;
        else slow=0;
        if (slow>=2 || (dt>=3000000000L && faults>=16384)) {
            reason="Pausa a T"+emitted+" · "+dt/1000000+" ms · "+faults+" fault maggiori";
            return false;
        }
        return true;
    }
    void finish() {
        if (reason!=null) throw new Pause(reason);
    }
}
