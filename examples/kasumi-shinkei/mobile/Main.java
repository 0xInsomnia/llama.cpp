package it.kasumi.shinkei;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Intent;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.os.ParcelFileDescriptor;
import android.os.SystemClock;
import android.provider.OpenableColumns;
import android.view.*;
import android.view.inputmethod.InputMethodManager;
import android.widget.*;
import java.io.*;
import java.security.MessageDigest;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class Main extends Activity {
    private static final ExecutorService worker=Executors.newSingleThreadExecutor();
    private static final int PAPER=0xfff9f7fe, MUTED=0xffb8b4c9, LILAC=0xffd0baff,
        DARK=0xff15131d, PANEL=0xff24212f, GREEN=0xff98e8c1;
    private static final int[] THREADS={1,2,3,4,5,6,8};
    private final Engine engine=new Engine();
    private final Conversation chat=new Conversation();
    private Bpe bpe;
    private volatile boolean stopped;
    private boolean running,fast;
    private int threads;
    private Uri model,checked;
    private SharedPreferences prefs;
    private LinearLayout feed;
    private ScrollView scroll;
    private EditText prompt;
    private TextView status,meters;
    private Button select,send,direct,reason,cores,bench,clear;

    private int dp(int px) { return Math.round(px*getResources().getDisplayMetrics().density); }
    private GradientDrawable surface(int color) {
        GradientDrawable d=new GradientDrawable();
        d.setColor(color); d.setCornerRadius(dp(15)); return d;
    }
    private LinearLayout box(int direction) {
        LinearLayout l=new LinearLayout(this);
        l.setOrientation(direction); l.setGravity(Gravity.CENTER_VERTICAL);
        return l;
    }
    private void add(LinearLayout parent,View child,int top) {
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,-2);
        lp.topMargin=dp(top); parent.addView(child,lp);
    }
    private void cell(LinearLayout parent,View child,float weight) {
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(0,-2,weight);
        if (parent.getChildCount()>0) lp.leftMargin=dp(6);
        parent.addView(child,lp);
    }
    private TextView label(String s,int size,int color) {
        TextView t=new TextView(this);
        t.setText(s); t.setTextSize(size); t.setTextColor(color); t.setLineSpacing(dp(2),1);
        return t;
    }
    private void paint(Button b,boolean selected) {
        b.setBackground(surface(selected ? LILAC : PANEL));
        b.setTextColor(selected ? DARK : LILAC);
    }
    private Button button(String s) {
        Button b=new Button(this);
        b.setAllCaps(false); b.setText(s); b.setTextSize(14);
        b.setMinWidth(0); b.setMinimumWidth(0); b.setMinHeight(dp(46));
        b.setPadding(dp(6),dp(6),dp(6),dp(6)); paint(b,false);
        return b;
    }
    private void setMode(boolean quick) {
        fast=quick; paint(direct,quick); paint(reason,!quick);
        direct.setSelected(quick); reason.setSelected(!quick);
        prefs.edit().putBoolean("fast",fast).apply();
    }

    @Override public void onCreate(Bundle bundle) {
        super.onCreate(bundle);
        prefs=getPreferences(MODE_PRIVATE);
        String saved=prefs.getString("model",null);
        if (saved!=null) model=Uri.parse(saved);
        threads=prefs.getInt("threads",4);

        LinearLayout page=box(LinearLayout.VERTICAL);
        page.setBackgroundColor(DARK);
        page.setOnApplyWindowInsetsListener((v,i)->{
            v.setPadding(i.getSystemWindowInsetLeft()+dp(16),i.getSystemWindowInsetTop()+dp(8),
                         i.getSystemWindowInsetRight()+dp(16),i.getSystemWindowInsetBottom()+dp(10));
            return i;
        });
        setContentView(page);
        scroll=new ScrollView(this);
        feed=box(LinearLayout.VERTICAL);
        feed.setGravity(Gravity.TOP);
        feed.setPadding(0,dp(6),0,dp(16));
        scroll.addView(feed);
        page.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));

        LinearLayout header=box(LinearLayout.HORIZONTAL);
        TextView title=label("Kasumi Shinkei",23,PAPER);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        cell(header,title,2.4f);
        clear=button("Nuova chat");
        cell(header,clear,1);
        add(feed,header,0);
        add(feed,label("0.2   /   SpikingBrain 2.0   ·   5B   ·   CPU locale",13,LILAC),2);
        select=button("Importa modello");
        add(feed,select,14);
        meters=label("",13,GREEN);
        add(feed,meters,10);
        LinearLayout tests=box(LinearLayout.HORIZONTAL);
        cores=button(threads+" thread"); bench=button("Benchmark  × 3");
        cell(tests,cores,1); cell(tests,bench,1.6f); add(feed,tests,10);
        add(feed,label("La chat resta in memoria durante la sessione. Fast risponde direttamente. Think dedica più token al ragionamento.",13,MUTED),12);
        // Keep chat controls accessible while scrolling through older turns.
        status=label("",13,MUTED);
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        add(page,status,6);
        LinearLayout mode=box(LinearLayout.HORIZONTAL);
        direct=button("Fast"); reason=button("Think");
        cell(mode,direct,1); cell(mode,reason,1);
        add(page,mode,8);
        setMode(prefs.getBoolean("fast",true));
        LinearLayout compose=box(LinearLayout.HORIZONTAL);
        prompt=new EditText(this);
        prompt.setHint("Scrivi a Kasumi…"); prompt.setHintTextColor(MUTED);
        prompt.setTextColor(PAPER); prompt.setTextSize(16); prompt.setMaxLines(3);
        prompt.setMinHeight(dp(48)); prompt.setBackground(surface(PANEL));
        prompt.setPadding(dp(14),dp(10),dp(12),dp(10));
        prompt.setFilters(new android.text.InputFilter[]{new android.text.InputFilter.LengthFilter(2400)});
        send=button("Invia"); paint(send,true);
        cell(compose,prompt,2.9f); cell(compose,send,1); add(page,compose,8);

        direct.setOnClickListener(v->setMode(true));
        reason.setOnClickListener(v->setMode(false));
        clear.setOnClickListener(v->{
            resetChat(); prompt.setText(""); status.setText("Nuova conversazione");
        });
        cores.setOnClickListener(v->pickThreads());
        bench.setOnClickListener(v->new AlertDialog.Builder(this).setTitle("Benchmark CPU")
            .setMessage("Tre prove consecutive di 32 token Think con lo stesso testo e "+threads+
                        " thread. La cronologia resta intatta. Puoi fermare la prova in ogni momento.")
            .setNegativeButton("Annulla",null).setPositiveButton("Avvia",(d,w)->launch(null)).show());
        select.setOnClickListener(v->startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT)
            .putExtra(Intent.EXTRA_ALLOW_MULTIPLE,true).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*")
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION|Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION),1));
        send.setOnClickListener(v->{
            if (running) { stopped=true; send.setEnabled(false); status.setText("Arresto…"); return; }
            String q=prompt.getText().toString().trim();
            if (q.isEmpty()) { prompt.setError("Scrivi una domanda."); return; }
            launch(q);
        });
        ready();
        worker.execute(this::sample);
    }

    private int controls;
    private void resetChat() {
        if (feed.getChildCount()>controls) feed.removeViews(controls,feed.getChildCount()-controls);
        worker.execute(chat::clear);
        scroll.scrollTo(0,0);
    }
    private void pickThreads() {
        String[] options=new String[THREADS.length];
        int current=0;
        for (int i=0;i<THREADS.length;i++) {
            options[i]=THREADS[i]+" thread";
            if (THREADS[i]==threads) current=i;
        }
        new AlertDialog.Builder(this).setTitle("Thread CPU").setSingleChoiceItems(options,current,(d,i)->{
            threads=THREADS[i]; cores.setText(options[i]);
            prefs.edit().putInt("threads",threads).apply(); d.dismiss();
        }).show();
    }
    private void ready() {
        if (controls==0) controls=feed.getChildCount();
        select.setText(model==null ? "Importa le 7 parti o un GGUF" : "Modello selezionato  ·  Cambia");
        paint(select,model==null);
        status.setText(model==null ? "Seleziona insieme le 7 parti. Servono altri 3,71 GB liberi." :
                       "Pronta · Verifica al primo utilizzo");
        idle();
    }
    private void busy() {
        stopped=false; running=true;
        for (View v:new View[]{select,clear,cores,bench,direct,reason,prompt}) v.setEnabled(false);
        send.setText("Stop"); send.setEnabled(true); send.setAlpha(1);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
    private void idle() {
        running=false;
        for (View v:new View[]{select,clear,cores,direct,reason,prompt}) v.setEnabled(true);
        send.setEnabled(model!=null); send.setAlpha(model==null ? 0.5f : 1f);
        bench.setEnabled(model!=null); bench.setAlpha(model==null ? 0.5f : 1f);
        send.setText("Invia"); getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
    private void finishWork() {
        runOnUiThread(()->{
            if (stopped) status.setText("Interrotto");
            idle();
        });
    }
    private void progress(String s) { runOnUiThread(()->status.setText(s)); }
    private String sample() {
        String value=Device.sample(this);
        runOnUiThread(()->meters.setText(value));
        return value;
    }
    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request,result,data);
        if (request!=1 || result!=RESULT_OK || data==null || running) return;
        ClipData clip=data.getClipData();
        if (clip!=null && clip.getItemCount()>1) {
            if (clip.getItemCount()!=7) { status.setText("Seleziona tutte e 7 le parti insieme."); return; }
            busy(); status.setText("Importazione…");
            worker.execute(()->assemble(clip));
            return;
        }
        if (data.getData()==null) return;
        if (!"content".equals(data.getData().getScheme())) return;
        model=data.getData();
        try { getContentResolver().takePersistableUriPermission(model,Intent.FLAG_GRANT_READ_URI_PERMISSION); }
        catch (SecurityException ignored) { /* Reopen with the picker next time. */ }
        prefs.edit().putString("model",model.toString()).apply();
        worker.execute(()->{ engine.close(); checked=null; }); resetChat(); ready();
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
            engine.close(); model=Uri.fromFile(dest); checked=model;
            prefs.edit().putString("model",model.toString()).apply();
            runOnUiThread(()->{
                resetChat(); ready(); status.setText("Modello verificato · Pronta");
            });
        } catch (Exception e) { progress("Errore · "+e.getMessage()); }
        finally { finishWork(); }
    }
    private void verify() throws Exception {
        if (model.equals(checked)) return;
        MessageDigest hash = MessageDigest.getInstance("SHA-256");
        try (InputStream f=getContentResolver().openInputStream(model)) {
            byte[] buf = new byte[1024*1024];
            long total=0, shown=-1; int n;
            while (!stopped && (n=f.read(buf))>0) {
                hash.update(buf,0,n); total+=n;
                if ((total>>27)!=shown) {
                    shown=total>>27;
                    progress("Verifica del modello · "+(total>>20)+" MiB");
                }
            }
        }
        if (stopped) return;
        if (!Parts.hex(hash.digest()).equals(expected()))
            throw new IOException("File incompleto. Per le parti seleziona tutti e 7 i file insieme.");
        checked=model;
    }
    private void bottom() { scroll.post(()->scroll.fullScroll(View.FOCUS_DOWN)); }
    private void update(TextView view,String text) {
        runOnUiThread(()->{
            boolean follow=feed.getHeight()-scroll.getScrollY()-scroll.getHeight()<dp(80);
            view.setText(text);
            if (follow) bottom();
        });
    }
    private void launch(String question) {
        if (running || model==null) return;
        getSystemService(InputMethodManager.class).hideSoftInputFromWindow(prompt.getWindowToken(),0);
        busy();
        if (question!=null) {
            TextView user=label(question,16,PAPER);
            user.setPadding(dp(13),dp(10),dp(13),dp(10));
            user.setBackground(surface(PANEL)); user.setTextIsSelectable(true);
            add(feed,user,18);
            prompt.setText("");
        }
        final int count=threads;
        final boolean quick=fast;
        final boolean test=question==null;
        String action=test ? "Benchmark  ·  3 × 32 token Think" : (quick ? "Fast" : "Think");
        add(feed,label(action+"  ·  "+count+" thread",13,LILAC),14);
        TextView output=label("",test ? 14 : 18,PAPER);
        output.setTextIsSelectable(true); add(feed,output,6);
        TextView stats=label("",13,MUTED); stats.setTextIsSelectable(true); add(feed,stats,6);
        bottom(); status.setText("Preparazione…");
        long start=System.nanoTime();
        worker.execute(()->{
            try {
                if (bpe==null) bpe=new Bpe(getAssets().open("vocab.bin"));
                verify();
                if (stopped) return;
                boolean warm=engine.ready(count);
                if (!warm) {
                    progress("Apertura del motore…");
                    try (ParcelFileDescriptor file=getContentResolver().openFileDescriptor(model,"r")) {
                        if (file==null || file.getStatSize()<0)
                            throw new IOException("Scegli una copia nella memoria interna.");
                        engine.open(file.getFd(),count);
                    }
                }
                if (stopped) return;
                String setup=(warm ? "Motore già aperto" : "Preparazione "+Timing.seconds(System.nanoTime()-start));
                if (test) benchmark(output,stats,setup,count);
                else generate(question,quick,output,stats,setup,start);
            } catch (Exception e) {
                engine.close(); checked=null;
                update(stats,"Errore · "+e.getMessage());
                progress("Operazione non riuscita");
                if (!test) runOnUiThread(()->prompt.setText(question));
            } finally { finishWork(); }
        });
    }

    private void generate(String question,boolean quick,TextView output,TextView stats,String setup,long start) {
        Conversation.Turn turn=chat.begin(bpe,question,quick);
        int limit=quick ? 256 : Conversation.OUTPUT;
        Timing timing=new Timing();
        long[] firstText={0};
        long[] nextSample={SystemClock.elapsedRealtime()+5000};
        int reused=engine.run(turn.prompt,limit,true,(id,step)->{
            if (stopped) return false;
            if (id<0) progress("Lettura · "+step+" / "+turn.prompt.length);
            else {
                timing.token();
                if (turn.accept(id)) {
                    String value=turn.answer();
                    if (!value.isEmpty() && !value.endsWith("\uFFFD")) {
                        if (firstText[0]==0) firstText[0]=System.nanoTime();
                        update(output,value);
                    }
                }
                progress((turn.answering ? "Risposta" : "Elaborazione")+" · "+turn.count+" / "+limit+" · "+timing.rate());
            }
            if (SystemClock.elapsedRealtime()>=nextSample[0]) {
                sample();
                nextSample[0]=SystemClock.elapsedRealtime()+5000;
            }
            return !stopped;
        });
        String metrics=timing.summary()+" · "+reused+" token riusati"
            +"\nPrima parola "+(firstText[0]==0 ? "—" : Timing.seconds(firstText[0]-start))
            +" · Totale "+Timing.seconds(System.nanoTime()-start);
        String answer=turn.answer();
        boolean complete=!stopped && !answer.isEmpty() && turn.count<limit;
        if (complete) chat.commit(turn);
        String note=stopped ? "Interrotto" : turn.count==limit ? "Limite raggiunto" :
                    answer.isEmpty() ? "Nessuna risposta finale" : "Completato";
        if (!complete) note+=" · Turno escluso dalla memoria";
        else if (turn.removed>0) note+=" · Esclusi "+turn.removed+" turni precedenti";
        update(stats,metrics+"\n"+setup+"\n"+sample());
        progress(note);
    }

    private void benchmark(TextView output,TextView stats,String setup,int threads) {
        // Fixed prompt, reset each trial, no chat mutation or text rendering.
        int[] ids=bpe.prompt("quanto fa 4+4",false);
        StringBuilder report=new StringBuilder("CPU · "+threads+" thread · "+setup+"\n"+sample());
        update(output,report.toString());
        for (int i=1;i<=3 && !stopped;i++) {
            final int trial=i;
            Timing timing=new Timing();
            engine.run(ids,32,false,(id,step)->{
                if (stopped) return false;
                if (id>=0) timing.token();
                progress("Prova "+trial+" / 3 · "+(id<0 ? "lettura" : timing.count+" / 32 · "+timing.rate()));
                return !stopped;
            });
            if (stopped) break;
            report.append("\n\nProva ").append(i).append("  ·  ").append(timing.summary())
                  .append("\n").append(sample());
            update(output,report.toString());
            if (timing.count!=32) {
                progress("Risposta terminata prima di 32 token. Prove non confrontabili.");
                return;
            }
        }
        if (!stopped) {
            update(stats,"Velocità dal primo all’ultimo token. Il tempo include la lettura del testo.");
            String result=report.toString();
            runOnUiThread(()->{
                Button copy=button("Copia risultati");
                copy.setOnClickListener(v->{
                    getSystemService(ClipboardManager.class).setPrimaryClip(
                        ClipData.newPlainText("Shinkei 0.2 · Benchmark",result));
                    copy.setText("Risultati copiati");
                });
                add(feed,copy,6);
                bottom();
            });
            progress("Benchmark completato · Chat invariata");
        }
    }

    @Override public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        if (level>=TRIM_MEMORY_RUNNING_LOW && !running) worker.execute(engine::close);
    }
    @Override protected void onDestroy() {
        stopped=true;
        worker.execute(engine::close);
        super.onDestroy();
    }
}
