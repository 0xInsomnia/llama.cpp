package it.kasumi.shinkei;

import android.app.Service;
import android.content.Intent;
import android.os.*;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/** Private :probe process. No persisted URI, chat text or user settings. */
public final class ProbeService extends Service {
    static final int RUN=1, STOP=2, PHASE=3, PART=4, DONE=5, FAILED=6;
    static final int LAYERS=-1, STRIPES=3, PAIRED=4, WINDOW=5, LIGHT=6, GATES=7;
    private static final AtomicBoolean active=new AtomicBoolean();
    private volatile boolean cancelled;
    private volatile Engine engine;
    private Messenger incoming;

    @Override public IBinder onBind(Intent intent) {
        if (incoming==null) incoming=new Messenger(new Handler(getMainLooper(),this::receive));
        return incoming.getBinder();
    }

    private boolean receive(Message msg) {
        if (msg.sendingUid!=android.os.Process.myUid()) return true;
        if (msg.what==STOP) { stopRun(); return true; }
        if (msg.what!=RUN || msg.replyTo==null) return true;
        Messenger target=msg.replyTo;
        int mode=msg.arg1;
        ParcelFileDescriptor file=msg.getData().getParcelable("file");
        if ((file==null)!=(mode==LIGHT) || mode<LAYERS || mode>GATES || !active.compareAndSet(false,true)) {
            if (file!=null) try { file.close(); } catch (Exception ignored) {}
            send(target,FAILED,"Servizio occupato o richiesta non valida","");
            return true;
        }
        cancelled=false;
        new Thread(()->run(target,file,mode),"Shinkei-probe").start();
        return true;
    }

    private void send(Messenger target,int kind,String value,String summary) {
        Message msg=Message.obtain(null,kind);
        Bundle data=new Bundle();
        data.putString("value",value);
        data.putString("summary",summary);
        msg.setData(data);
        try { target.send(msg); }
        catch (RemoteException disconnected) { stopRun(); }
    }

    private void run(Messenger target,ParcelFileDescriptor file,int mode) {
        Consumer<String> progress=s->send(target,PHASE,s,"");
        Consumer<String> checkpoint=s->send(target,PART,s,"");
        BooleanSupplier stop=()->cancelled || Device.thermalLevel(this)>=3;
        LayerTest.Result result=null;
        String error="Test interrotto";
        try (ParcelFileDescriptor fd=file) {
            progress.accept("Avvio processo di prova");
            if (!Engine.available) throw new IllegalStateException("Libreria ARM64 non disponibile");
            if (mode==LIGHT) {
                result=WindowProbe.run(Engine::sampleAdaptive,stop,progress,()->Device.thermalLevel(this),
                        ()->Device.headroom(this),checkpoint);
            } else {
                Bpe bpe=new Bpe(getAssets().open("vocab.bin"));
                if (stop.getAsBoolean()) throw new IllegalStateException(error);
                try (Engine local=new Engine()) {
                    engine=local;
                    local.protect(Device.protection(this));
                    if (mode==GATES) {
                        String hash;
                        try (java.io.BufferedReader reader=new java.io.BufferedReader(
                                new java.io.InputStreamReader(getAssets().open("model.sha256")))) {
                            hash=reader.readLine().trim();
                        }
                        result=GateTest.run(local,fd.getFd(),bpe,getNoBackupFilesDir(),hash,()->cancelled,
                                progress,()->Device.thermalLevel(this),()->Device.headroom(this),checkpoint);
                    } else if (mode==WINDOW) {
                        result=StorageTest.windows(local,fd.getFd(),bpe,stop,progress,
                                ()->Device.thermalLevel(this),()->Device.headroom(this),checkpoint);
                    } else if (mode==PAIRED) {
                        result=PairedTest.run(local,fd.getFd(),bpe,stop,progress,()->Device.battery(this),
                                ()->Device.thermalLevel(this),()->Device.headroom(this),checkpoint);
                    } else if (mode==STRIPES) {
                        result=StripeTest.run(local,fd.getFd(),bpe,stop,progress,()->Device.battery(this),
                                ()->Device.thermalLevel(this),()->Device.headroom(this),checkpoint);
                    } else if (mode==LAYERS) {
                        result=LayerTest.run(local,fd.getFd(),bpe,stop,progress,()->Device.battery(this));
                    } else {
                        result=AcceleratorTest.run(local,fd.getFd(),bpe,stop,progress,()->Device.battery(this),mode,checkpoint);
                    }
                }
            }
        } catch (Exception | LinkageError | OutOfMemoryError problem) {
            result=null;
            error=problem instanceof PressureGuard.Pause ? "Protezione attiva" : problem.getClass().getSimpleName();
            if ((problem instanceof IllegalStateException || problem instanceof java.io.IOException) && problem.getMessage()!=null)
                error+=" · "+problem.getMessage();
        } finally {
            engine=null;
            active.set(false);
        }
        if (cancelled || result==null) send(target,FAILED,cancelled ? "Prova interrotta" : error,"");
        else send(target,DONE,result.full,result.summary);
    }

    private void stopRun() {
        cancelled=true;
        Engine current=engine;
        if (current!=null) current.stop();
    }
    @Override public boolean onUnbind(Intent intent) { stopRun(); return false; }
    @Override public void onDestroy() { stopRun(); super.onDestroy(); }
    @Override public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        if (level>=TRIM_MEMORY_RUNNING_LOW && level!=TRIM_MEMORY_UI_HIDDEN) stopRun();
    }
}
