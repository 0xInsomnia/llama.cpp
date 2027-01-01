package it.kasumi.shinkei;

import android.content.*;
import android.os.*;
import java.util.function.Consumer;

/** Main-thread owner of one one-shot binding. Never resubmit after death. */
final class ProbeClient implements ServiceConnection {
    interface Completion { void accept(String report,String summary,boolean complete); }
    private final Context app;
    private final SharedPreferences prefs;
    private final Consumer<String> progress;
    private final Completion callback;
    private final int mode;
    private final Handler handler=new Handler(Looper.getMainLooper());
    private final Messenger reply=new Messenger(new Handler(Looper.getMainLooper(),this::receive));
    private final Runnable timeout=()->cancel("Nessuna risposta dal processo di prova");
    private ParcelFileDescriptor model;
    private Messenger remote;
    private boolean bound,done;
    private String phase="Connessione al laboratorio",partial="";
    static final String PENDING="probe131-pending";

    ProbeClient(Context context,SharedPreferences state,ParcelFileDescriptor file,int profile,
                Consumer<String> update,Completion completion) {
        app=context.getApplicationContext();
        prefs=state;
        model=file;
        mode=profile;
        progress=update;
        callback=completion;
    }
    private void watch() {
        handler.removeCallbacks(timeout);
        handler.postDelayed(timeout,remote==null ? 20000L : 90000L);
    }
    private void save() {
        prefs.edit().putString(PENDING,partial+"\nUltima fase · "+phase).apply();
    }
    void start() {
        save(); progress.accept(phase);
        try {
            bound=app.bindService(new Intent(app,ProbeService.class),this,Context.BIND_AUTO_CREATE);
        } catch (RuntimeException e) { bound=false; }
        if (!bound) finish("Servizio di prova non disponibile","",false);
        else watch();
    }
    private void closeFile() {
        if (model!=null) try { model.close(); } catch (Exception ignored) {}
        model=null;
    }
    @Override public void onServiceConnected(ComponentName name,IBinder binder) {
        if (done) return;
        if (remote!=null || (model==null && mode!=ProbeService.LIGHT)) { lost(); return; }
        remote=new Messenger(binder);
        Message msg=Message.obtain(null,ProbeService.RUN);
        msg.arg1=mode;
        msg.replyTo=reply;
        Bundle data=new Bundle();
        if (model!=null) data.putParcelable("file",model);
        msg.setData(data);
        try { remote.send(msg); watch(); }
        catch (RemoteException | RuntimeException e) { lost(); }
        finally { closeFile(); }
    }
    @Override public void onServiceDisconnected(ComponentName name) { lost(); }
    @Override public void onBindingDied(ComponentName name) { lost(); }
    @Override public void onNullBinding(ComponentName name) { lost(); }
    private void lost() { finish("Il processo di prova si è chiuso","",false); }
    void cancel(String reason) {
        if (done) return;
        if (remote!=null) try { remote.send(Message.obtain(null,ProbeService.STOP)); }
        catch (RemoteException | RuntimeException ignored) {}
        finish(reason,"",false);
    }
    private boolean receive(Message msg) {
        if (done || msg.sendingUid!=android.os.Process.myUid()) return true;
        Bundle data=msg.getData();
        String value=data.getString("value","");
        switch (msg.what) {
            case ProbeService.PHASE: phase=value; progress.accept(value); save(); watch(); break;
            case ProbeService.PART: partial=value; save(); watch(); break;
            case ProbeService.DONE: finish(value,data.getString("summary",""),true); break;
            case ProbeService.FAILED: finish(value,"",false); break;
            default: break;
        }
        return true;
    }
    private void finish(String value,String summary,boolean complete) {
        if (done) return;
        done=true;
        handler.removeCallbacks(timeout);
        closeFile();
        if (bound) try { app.unbindService(this); } catch (RuntimeException ignored) {}
        bound=false;
        remote=null;
        if (!complete) {
            summary=value+"\nUltima fase · "+phase;
            value="Shinkei Lab 0.25 · Rapporto parziale\n"+summary+"\n\n"+partial;
        }
        callback.accept(value,summary,complete);
    }
}
