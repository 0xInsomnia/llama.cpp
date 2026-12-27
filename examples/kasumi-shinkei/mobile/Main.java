package it.kasumi.shinkei;

import android.app.Activity;
import android.content.Intent;
import android.content.ClipData;
import android.database.Cursor;
import android.provider.OpenableColumns;
import java.util.HashMap;
import java.util.Map;
import android.content.SharedPreferences;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.os.ParcelFileDescriptor;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.concurrent.*;

public final class Main extends Activity {
    static { System.loadLibrary("shinkei"); }
    private native void decode(int fd, int[] prompt, int limit);

    private static final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final ByteArrayOutputStream text = new ByteArrayOutputStream();
    private volatile boolean stopped;
    private boolean running, answering;
    private int promptLength, generated;
    private Bpe bpe;
    private Uri model;
    private SharedPreferences prefs;
    private LinearLayout root;
    private EditText prompt;
    private TextView status, output;
    private Button select, send;
    private static final int PAPER=0xfff6f2fa, MUTED=0xffb7b2c7, LILAC=0xffd0baff, DARK=0xff16141e;

    private int dp(int x) { return Math.round(x*getResources().getDisplayMetrics().density); }
    private void add(View v, int margin) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1,-2);
        lp.topMargin = dp(margin);
        root.addView(v,lp);
    }
    private TextView label(String s, int size, int color, int margin) {
        TextView v = new TextView(this);
        v.setText(s); v.setTextSize(size); v.setTextColor(color); v.setLineSpacing(dp(3),1f);
        add(v,margin); return v;
    }
    private GradientDrawable surface(int color) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(color); d.setCornerRadius(dp(15)); return d;
    }
    private Button button(String s, boolean primary) {
        Button b = new Button(this);
        b.setAllCaps(false); b.setText(s); b.setTextSize(16); b.setMinHeight(dp(52));
        b.setTextColor(primary ? DARK : LILAC); b.setBackground(surface(primary ? LILAC : 0xff302a40));
        add(b,14); return b;
    }
    @Override public void onCreate(Bundle bundle) {
        super.onCreate(bundle);
        prefs = getPreferences(MODE_PRIVATE);
        String saved = prefs.getString("model",null);
        if (saved != null) model = Uri.parse(saved);
        ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(DARK);
        scroll.setOnApplyWindowInsetsListener((v,i)->{
            v.setPadding(i.getSystemWindowInsetLeft(),i.getSystemWindowInsetTop(),
                         i.getSystemWindowInsetRight(),i.getSystemWindowInsetBottom());
            return i;
        });
        root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(22),dp(26),dp(22),dp(40));
        scroll.addView(root);
        setContentView(scroll);
        label("Kasumi Shinkei",29,PAPER,0).setTypeface(Typeface.DEFAULT_BOLD);
        label("SpikingBrain 2.0 Think  ·  5B  ·  CPU locale",14,LILAC,4);
        select = button("Importa le 7 parti o un GGUF",false);
        status = label("",14,MUTED,12);
        label("Domanda",16,PAPER,24);
        prompt = new EditText(this);
        prompt.setHint("Scrivi un messaggio…"); prompt.setHintTextColor(MUTED);
        prompt.setTextColor(PAPER); prompt.setMinLines(3); prompt.setMaxLines(6);
        prompt.setGravity(Gravity.TOP|Gravity.START);
        prompt.setBackground(surface(0xff24212e)); prompt.setPadding(dp(15),dp(14),dp(15),dp(14));
        prompt.setFilters(new android.text.InputFilter[]{new android.text.InputFilter.LengthFilter(1200)});
        add(prompt,10);
        send = button("Genera risposta",true);
        output = label("",18,PAPER,20); output.setTextIsSelectable(true);
        label("Ogni domanda avvia una nuova sessione. Il modello resta sul dispositivo.",13,MUTED,14);
        select.setOnClickListener(v->startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT)
            .putExtra(Intent.EXTRA_ALLOW_MULTIPLE,true)
            .addCategory(Intent.CATEGORY_OPENABLE).setType("*/*")
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION|Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION),1));
        send.setOnClickListener(v->{
            if (running) { stopped=true; send.setEnabled(false); status.setText("Arresto…"); return; }
            String q = prompt.getText().toString().trim();
            if (q.isEmpty()) { prompt.setError("Scrivi una domanda."); return; }
            stopped=false; running=true; output.setText(""); select.setEnabled(false);
            send.setText("Interrompi"); status.setText("Caricamento…");
            getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            worker.execute(()->generate(q));
        });
        ready();
    }
    private void ready() {
        select.setText(model==null ? "Importa le 7 parti o un GGUF" : "Cambia modello");
        status.setText(model==null ? "Tieni premuta la prima parte e seleziona tutte e 7 insieme. Servono 3,71 GB liberi oltre ai download." :
                       "Modello selezionato. La verifica avviene al primo avvio.");
        send.setEnabled(model!=null); send.setAlpha(model==null ? 0.5f : 1f);
    }
    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request,result,data);
        if (request!=1 || result!=RESULT_OK || data==null || running) return;
        ClipData clip=data.getClipData();
        if (clip!=null && clip.getItemCount()>1) {
            if (clip.getItemCount()!=7) { status.setText("Seleziona tutte e 7 le parti insieme."); return; }
            stopped=false; running=true; select.setEnabled(false); send.setEnabled(true);
            send.setAlpha(1f); send.setText("Interrompi"); status.setText("Importazione…");
            getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            worker.execute(()->assemble(clip));
            return;
        }
        if (data.getData()==null) return;
        if (!"content".equals(data.getData().getScheme())) return;
        model=data.getData();
        try { getContentResolver().takePersistableUriPermission(model,Intent.FLAG_GRANT_READ_URI_PERMISSION); }
        catch (SecurityException ignored) { /* Reopen with the picker next time. */ }
        prefs.edit().putString("model",model.toString()).apply();
        checked=null; ready();
    }
    private String expected() throws IOException {
        try (BufferedReader r=new BufferedReader(new InputStreamReader(getAssets().open("model.sha256")))) {
            return r.readLine().trim();
        }
    }
    private void assemble(ClipData clip) {
        try {
            Map<Integer,Parts.Source> parts=new HashMap<>();
            for (int i=0;i<clip.getItemCount();i++) {
                Uri uri=clip.getItemAt(i).getUri();
                if (uri==null || !"content".equals(uri.getScheme())) throw new IOException("Selezione non valida.");
                try (Cursor c=getContentResolver().query(uri,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)) {
                    if (c==null || !c.moveToFirst()) throw new IOException("Nome file mancante.");
                    Parts.add(parts,c.getString(0),()->getContentResolver().openInputStream(uri));
                }
            }
            File dest=new File(getFilesDir(),"think.gguf");
            // A killed process may leave a partial import in private storage.
            File[] leftovers=getFilesDir().listFiles((dir,n)->n.startsWith("assembling-") && n.endsWith(".tmp"));
            if (leftovers!=null) for (File old : leftovers) old.delete();
            long size;
            try (DataInputStream in=new DataInputStream(getAssets().open("model.size"))) {
                size=in.readLong();
            }
            long[] last={-1};
            Parts.copy(parts,dest,size,expected(),total->{
                long percent=total*100/size;
                if (percent!=last[0]) { last[0]=percent; progress("Importazione e verifica · "+percent+"%"); }
                return !stopped;
            });
            model=Uri.fromFile(dest); checked=model;
            prefs.edit().putString("model",model.toString()).apply();
            runOnUiThread(()->{
                ready(); status.setText("Modello verificato. Puoi eliminare le 7 parti dai Download.");
            });
        } catch (Exception e) { progress("Errore · "+e.getMessage()); }
        finally { finishWork(); }
    }
    private void finishWork() {
        runOnUiThread(()->{
            if (stopped) status.setText("Interrotto");
            running=false; select.setEnabled(true); send.setEnabled(model!=null);
            send.setAlpha(model==null ? 0.5f : 1f);
            send.setText("Genera risposta"); getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        });
    }
    private Uri checked;
    private void progress(String s) { runOnUiThread(()->status.setText(s)); }
    private void verify() throws Exception {
        if (model.equals(checked)) return;
        MessageDigest hash = MessageDigest.getInstance("SHA-256");
        try (InputStream f=getContentResolver().openInputStream(model)) {
            byte[] buf = new byte[1024*1024];
            long total=0; int n;
            while (!stopped && (n=f.read(buf))>0) {
                hash.update(buf,0,n); total+=n;
                if ((total>>20)%128==0) progress("Verifica del modello · "+(total>>20)+" MiB");
            }
        }
        if (stopped) return;
        if (!Parts.hex(hash.digest()).equals(expected()))
            throw new IOException("File incompleto. Per le parti seleziona tutti e 7 i file insieme.");
        checked=model;
    }
    private void generate(String question) {
        try {
            if (bpe==null) bpe=new Bpe(getAssets().open("vocab.bin"));
            int[] ids=bpe.prompt(question);
            if (ids.length>1024) throw new IOException("Accorcia il testo a 1.024 token.");
            generated=0; promptLength=ids.length; text.reset(); answering=false;
            verify();
            if (stopped) return;
            progress("Avvio del motore…");
            long start=SystemClock.elapsedRealtime();
            try (ParcelFileDescriptor file=getContentResolver().openFileDescriptor(model,"r")) {
                if (file==null || file.getStatSize()<0) throw new IOException("Scegli una copia nella memoria interna.");
                decode(file.getFd(),ids,512);
            }
            long elapsed=SystemClock.elapsedRealtime()-start;
            String result=!answering || text.size()==0 ? "Nessuna risposta finale" :
                          generated==512 ? "Limite raggiunto" : "Completato";
            progress(result+" · "+generated+" token generati · "+(elapsed/1000)+" s");
        } catch (Exception e) {
            checked=null; progress("Errore · "+e.getMessage());
        } finally { finishWork(); }
    }
    private boolean onStep(int id, int step) {
        if (stopped) return false;
        if (id>=0) generated++;
        if (id<0) progress("Lettura · "+step+" / "+promptLength);
        else if (id==151668) { answering=true; progress("Risposta…"); }
        else if (!answering) progress("Elaborazione · "+(step-promptLength+1)+" / 512");
        else {
            byte[] piece=bpe.piece(id);
            text.write(piece,0,piece.length);
            String current=new String(text.toByteArray(),StandardCharsets.UTF_8).trim();
            if (!current.endsWith("\uFFFD")) runOnUiThread(()->output.setText(current));
        }
        return true;
    }
    @Override protected void onDestroy() {
        stopped=true; super.onDestroy();
    }
}
