package it.kasumi.shinkei;

import android.app.*;
import android.content.*;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.*;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.security.MessageDigest;
import java.util.concurrent.*;
import static java.nio.charset.StandardCharsets.UTF_8;

public final class Vision extends Activity {
    private static final ExecutorService worker=Executors.newSingleThreadExecutor();
    private static final int PAPER=0xfffaf7ff, LILAC=0xffd0baff, GREEN=0xff98e8c1, DARK=0xff15131d, PANEL=0xff292536;
    private static final String BASE="https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF/resolve/9d3aebb998fcf084086a3d1c60c31035fcfbf8e1/Huihui-Qwen3.5-4B-abliterated.";
    private static final String[] SUFFIX={"Q4_K_M.gguf","mmproj-Q8_0.gguf"};
    private static final String[] NAME={"q35.bin","eye.bin"};
    private static final long[] SIZE={2707514688L,366894720L};
    private static final String[] HASH={"423f10b6ec2d99c3378143d7cd3b80eb4887b3ed92103103ac59173b404f4f7c",
        "650e2af8754b8b10e21debdbaf352cab43cd2435ec8ed56b893b9b581ae4a95c"};
    private static native void release();
    private native long[] measure(byte[] home,int phase);
    private final Runnable expire=()->worker.execute(Vision::release);
    private boolean loaded;
    private void unload(){
        if(!loaded)return;
        status.removeCallbacks(expire);
        worker.execute(Vision::release);
    }
    private static native void cancel(boolean value);
    private native byte[] generate(byte[] dir,byte[] question,byte[] previous,byte[] last,byte[] rgb,int w,int h,boolean events,int limit);
    private volatile boolean stopped;
    private boolean running;
    private TextView status,reply,history;
    private Button send,attach,reset,setup,auto,compare;
    private final Button[] imports=new Button[2];
    private LinearLayout files;
    private ScrollView scroll;
    private Switch pulse;
    private EditText input;
    private ImageView preview;
    private Bitmap image;
    private final RecentTurns turns=new RecentTurns();
    private String partial="";
    private volatile String interruption="";
    private volatile boolean waiting;
    private long started;
    private final Runnable elapsed=new Runnable(){
        public void run(){
            if(!running||stopped||!waiting)return;
            long seconds=(SystemClock.elapsedRealtime()-started)/1000;
            status.setText((image==null?"Preparo la risposta":"Analizzo la foto")+" · "+seconds+" s");
            status.postDelayed(this,1000);
        }
    };
    private PressureGuard guard;
    private boolean testing;
    private int dp(int x){return Math.round(x*getResources().getDisplayMetrics().density);}
    private LinearLayout box(int axis){
        LinearLayout l=new LinearLayout(this);l.setOrientation(axis);l.setGravity(Gravity.CENTER_VERTICAL);return l;
    }
    private void add(LinearLayout l,View child){
        boolean row=l.getOrientation()==LinearLayout.HORIZONTAL;
        LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(row?0:-1,-2,row?1:0);
        p.setMargins(dp(2),dp(4),dp(2),dp(3));l.addView(child,p);
    }
    private TextView text(LinearLayout l,String s,int size,int color){
        TextView t=new TextView(this);t.setText(s);t.setTextColor(color);t.setTextSize(size);add(l,t);return t;
    }
    private Button button(LinearLayout l,String label,boolean primary,View.OnClickListener action){
        Button b=new Button(this);b.setText(label);b.setTextSize(14);b.setAllCaps(false);
        GradientDrawable bg=new GradientDrawable();bg.setCornerRadius(dp(14));bg.setColor(primary?LILAC:PANEL);
        b.setBackground(bg);b.setTextColor(primary?DARK:PAPER);b.setMinHeight(dp(46));b.setPadding(dp(6),dp(4),dp(6),dp(4));
        b.setOnClickListener(action);add(l,b);return b;
    }
    private File data(int i){return new File(getNoBackupFilesDir(),NAME[i]);}
    private boolean ready(int i){return data(i).length()==SIZE[i];}
    private void refresh(){
        setup.setText((ready(0)?"Testo ✓":"Configura testo")+(ready(1)?"   ·   Visione ✓":"   ·   Aggiungi visione")+"   ▾");
        for(int i=0;i<2;i++) imports[i].setText(ready(i)?"Verificato ✓":"Importa file");
        compare.setEnabled(!running && ready(0));
        compare.setAlpha(compare.isEnabled()?1f:.45f);
        auto.setEnabled(!running && ready(0) && ready(1));
        auto.setAlpha(auto.isEnabled()?1f:.45f);
        attach.setEnabled(!running && ready(1));
        attach.setAlpha(attach.isEnabled()?1f:.45f);
        attach.setText(image==null?"Foto":"Rimuovi");
        send.setText(running?"Stop":"Invia");
        for(View v:new View[]{pulse,reset,setup,input,imports[0],imports[1]}) v.setEnabled(!running);
        if(running) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
    @Override public void onCreate(Bundle state){
        super.onCreate(state);
        LinearLayout root=box(LinearLayout.VERTICAL);root.setBackgroundColor(DARK);
        root.setOnApplyWindowInsetsListener((v,i)->{
            v.setPadding(i.getSystemWindowInsetLeft()+dp(14),i.getSystemWindowInsetTop()+dp(8),
                i.getSystemWindowInsetRight()+dp(14),i.getSystemWindowInsetBottom()+dp(8));return i;});
        setContentView(root);
        try {System.loadLibrary("kasumi35");} catch(UnsatisfiedLinkError e){
            text(root,"Motore Qwen non disponibile su questo dispositivo.",16,PAPER);return;
        }
        LinearLayout title=box(LinearLayout.HORIZONTAL);add(root,title);
        text(title,"Shinkei  /  0.35",19,LILAC).setTypeface(Typeface.DEFAULT_BOLD);
        reset=button(title,"Nuova chat",false,v->{
            unload();turns.clear();history.setText("");reply.setText("");input.setText("");setPhoto(null);status.setText("Nuova chat · offline");});
        text(root,"Huihui Qwen3.5 · 4B   /   CPU · 5 thread",13,GREEN);
        scroll=new ScrollView(this);
        root.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        LinearLayout body=box(LinearLayout.VERTICAL);scroll.addView(body);
        setup=button(body,"File",false,v->files.setVisibility(files.getVisibility()==View.VISIBLE?View.GONE:View.VISIBLE));
        files=box(LinearLayout.VERTICAL);add(body,files);
        text(files,"Scarica nel browser e importa i file GGUF. Serve spazio per una copia privata. Per la sola chat basta il primo file.",14,PAPER);
        for(int i=0;i<2;i++){
            final int ix=i;
            text(files,i==0?"1   Modello · Q4_K_M · 2,71 GB":"2   Visione · mmproj Q8 · 367 MB",14,LILAC);
            LinearLayout row=box(LinearLayout.HORIZONTAL);add(files,row);
            button(row,"Scarica",false,v->{
                if(running)return;
                try{startActivity(new Intent(Intent.ACTION_VIEW,Uri.parse(BASE+SUFFIX[ix]+"?download=true")));}
                catch(ActivityNotFoundException e){status.setText("Nessun browser disponibile");}});
            imports[i]=button(row,"Importa",false,v->pick(ix));
        }
        auto=button(files,"Controllo automatico · 2 immagini",false,v->selfTest());
        button(files,"Rimuovi le copie private",false,v->{
            if(!running)new AlertDialog.Builder(this).setTitle("Eliminare i file Qwen interni?")
                .setMessage("I download e il modello 5B restano intatti.").setNegativeButton("Annulla",null)
                .setPositiveButton("Elimina",(d,w)->{
                    unload();for(int i=0;i<2;i++)data(i).delete();
                    setPhoto(null);refresh();status.setText(ready(0)||ready(1)?"Eliminazione incompleta":"Copie interne rimosse");}).show();});
        if(ready(0))files.setVisibility(View.GONE);
        text(body,"Scrivi oppure allega una foto. Uso gli scambi recenti che entrano nel contesto. La foto resta attiva finché la rimuovi.",14,0xffbbb5cb);
        history=text(body,"",15,0xffc7bed8);history.setTextIsSelectable(true);
        preview=new ImageView(this);preview.setAdjustViewBounds(true);preview.setMaxHeight(dp(165));
        preview.setVisibility(View.GONE);add(body,preview);
        reply=text(body,"",18,PAPER);reply.setTextIsSelectable(true);reply.setLineSpacing(dp(3),1f);
        status=text(root,"Offline · testo e una foto per volta",13,GREEN);status.setTextIsSelectable(true);
        loaded=true;
        LinearLayout speed=box(LinearLayout.HORIZONTAL);add(root,speed);
        pulse=new Switch(this);pulse.setText("Impulsi IT · Lab");pulse.setTextSize(14);pulse.setTextColor(LILAC);add(speed,pulse);
        compare=button(speed,"Confronta · 4 × 32",false,v->comparePulses());
        pulse.setOnCheckedChangeListener((btn,checked)->{
            unload();
            status.setText(checked?"Impulsi sperimentali · Vocabolario selettivo sui testi italiani. Per altre lingue usa Denso.":"Denso · vocabolario completo");
        });
        input=new EditText(this);input.setHint("Chiedi a Kasumi…");input.setTextColor(PAPER);
        input.setHintTextColor(0xffaaa4bb);input.setMaxLines(4);input.setTextSize(16);add(root,input);
        LinearLayout buttons=box(LinearLayout.HORIZONTAL);add(root,buttons);
        attach=button(buttons,"Foto",false,v->{if(image!=null)setPhoto(null);else pick(2);});
        send=button(buttons,"Invia",true,v->{if(running)stopWork();else ask();});
        refresh();
    }
    private void setPhoto(Bitmap b){
        image=b;preview.setImageBitmap(b);preview.setVisibility(b==null?View.GONE:View.VISIBLE);refresh();
    }
    private void pick(int kind){
        if(running)return;
        try{startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
            .putExtra(Intent.EXTRA_LOCAL_ONLY,true).setType(kind==2?"image/*":"*/*"),100+kind);}
        catch(ActivityNotFoundException e){status.setText("Selettore file non disponibile");}
    }
    private interface Job{void run()throws Exception;}
    private void submit(String label,Job job){
        status.removeCallbacks(expire);
        running=true;stopped=false;interruption="";refresh();status.setText(label);
        if(waiting){started=SystemClock.elapsedRealtime();status.postDelayed(elapsed,1000);}
        worker.execute(()->{
            try{if(!stopped)job.run();}
            catch(Exception|OutOfMemoryError e){
                release();
                String reason=e instanceof OutOfMemoryError?"Memoria esaurita":e.getMessage();
                runOnUiThread(()->{
                    if(!stopped)status.setText(reason==null?"Operazione fallita":reason);
                });
            }finally{runOnUiThread(()->{
                waiting=false;status.removeCallbacks(elapsed);
                if(stopped)status.setText(interruption+" · Puoi riprovare");
                running=false;refresh();
                if(!stopped && !isDestroyed() && !isFinishing() && !isChangingConfigurations())status.postDelayed(expire,90000);
            });}
        });
    }
    private void copy(Uri uri,int i)throws Exception{
        release();
        File dir=getNoBackupFilesDir(),part=new File(dir,NAME[i]+".part");
        part.delete();
        if(dir.getUsableSpace()<SIZE[i]+128L*1048576)throw new IOException("Spazio libero insufficiente per la copia");
        MessageDigest hash=MessageDigest.getInstance("SHA-256");
        try{
            try(InputStream in=getContentResolver().openInputStream(uri);FileOutputStream out=new FileOutputStream(part)){
                if(in==null)throw new IOException("Apertura fallita");
                byte[] buf=new byte[512*1024];long total=0;int was=-1;
                for(int n;(n=in.read(buf))!=-1;){
                    if(stopped)throw new IOException("Interrotto");
                    total+=n;if(total>SIZE[i])throw new IOException("File troppo grande. Controlla la variante.");
                    hash.update(buf,0,n);out.write(buf,0,n);
                    int pct=(int)(100*total/SIZE[i]);if(pct!=was){was=pct;runOnUiThread(()->status.setText("Verifica e copia · "+pct+"%"));}
                }
                if(total!=SIZE[i])throw new IOException("Dimensione errata o download incompleto");
                out.getFD().sync();
            }
            StringBuilder hex=new StringBuilder();for(byte b:hash.digest())hex.append(String.format(java.util.Locale.ROOT,"%02x",b&255));
            if(!HASH[i].equals(hex.toString()))throw new IOException("File diverso da quello previsto. Copia scartata.");
            if(stopped||!part.renameTo(data(i)))throw new IOException("Copia non salvata");
            runOnUiThread(()->{
                status.setText(i==0?"Modello verificato · chat pronta":"Componente visivo verificato");
                if(ready(0)&&ready(1))files.setVisibility(View.GONE);});
        }finally{part.delete();}
    }
    @Override protected void onActivityResult(int request,int result,Intent intent){
        super.onActivityResult(request,result,intent);
        if(result!=RESULT_OK||intent==null||intent.getData()==null||running)return;
        Uri uri=intent.getData();
        if(request==102)submit("Apro la foto…",()->{
            Bitmap b=ImageDecoder.decodeBitmap(ImageDecoder.createSource(getContentResolver(),uri),(decoder,info,source)->{
                decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
                int w=info.getSize().getWidth(),h=info.getSize().getHeight();
                float scale=Math.min(1f,768f/Math.max(w,h));
                decoder.setTargetSize(Math.max(1,Math.round(w*scale)),Math.max(1,Math.round(h*scale)));});
            if(Math.min(b.getWidth(),b.getHeight())<24)throw new IOException("Foto troppo stretta");
            runOnUiThread(()->{setPhoto(b);status.setText("Foto pronta · "+b.getWidth()+" × "+b.getHeight());bottom();});
        });
        else if(request==100||request==101)submit("Verifica…",()->copy(uri,request-100));
    }
    private void bottom(){scroll.post(()->scroll.scrollTo(0,scroll.getChildAt(0).getHeight()));}
    private void stream(byte[] bytes,long faults){
        if(!guard.observe(1,System.nanoTime(),faults))guard.finish();
        String value=new String(bytes,UTF_8);
        if(value.endsWith("\ufffd"))return;
        partial=value;
        if(!testing){
            boolean first=waiting;
            waiting=false;
            runOnUiThread(()->{
                if(first && !stopped)status.setText("Sto scrivendo…");
                reply.setText(value);bottom();
            });
        }
    }
    private void tick(long faults){
        if(!guard.observe(1,System.nanoTime(),faults))guard.finish();
    }
    private void comparePulses(){
        if(running || !ready(0))return;
        files.setVisibility(View.GONE);
        submit("Confronto impulsi…",()->{
            PulseTrial report=new PulseTrial();
            byte[] home=getNoBackupFilesDir().getAbsolutePath().getBytes(UTF_8);
            release();
            cancel(false);
            try{
                for(int phase=0;phase<=4;phase++){
                    if(stopped)return;
                    String phaseName=PulseTrial.label(phase);
                    runOnUiThread(()->{if(!stopped)status.setText(phaseName+" · Stessi ingressi");});
                    guard=Device.protection(this);guard.beforeOpen();guard.begin(System.nanoTime());
                    int before=Device.thermalLevel(this);
                    long[] row=measure(home,phase);
                    guard.finish();
                    if(phase>0)report.add(row,before,Device.thermalLevel(this));
                }
                String result=report.report()+"\n"+Device.hardware(this)+"\n"+Device.sample(this);
                runOnUiThread(()->{
                    if(stopped || isFinishing() || isDestroyed())return;
                    status.setText("Confronto terminato");
                    new AlertDialog.Builder(this).setTitle("Denso e impulsi").setMessage(result)
                        .setNegativeButton("Chiudi",null).setPositiveButton("Copia rapporto",(d,w)->
                            getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("Shinkei 0.35",result))).show();
                });
            }finally{release();}
        });
    }
    private void selfTest(){
        if(running || !ready(0) || !ready(1))return;
        files.setVisibility(View.GONE);
        submit("Controllo visivo…",()->{
            StringBuilder report=new StringBuilder("Shinkei 0.35 · Qwen3.5 4B · 5 thread\n")
                .append(Device.hardware(this)).append("\n").append(Device.sample(this));
            String[] colors={"blu","rosso"};
            int[] inks={0x0044ed,0xec2020};
            int hits=0;
            testing=true;
            try{
                for(int i=0;i<2;i++){
                    if(stopped)return;
                    String phase=(i==0?"1/2 · Denso":"2/2 · Impulsi");
                    runOnUiThread(()->status.setText(phase));
                    byte[] pixels=new byte[320*320*3];
                    for(int y=0,k=0;y<320;y++)for(int x=0;x<320;x++){
                        int color=(x-160)*(x-160)+(y-160)*(y-160)<=14400?inks[i]:0xffffff;
                        pixels[k++]=(byte)(color>>16);pixels[k++]=(byte)(color>>8);pixels[k++]=(byte)color;
                    }
                    guard=Device.protection(this);guard.beforeOpen();guard.begin(System.nanoTime());
                    partial="";cancel(false);if(stopped)return;
                    String stats=new String(generate(getNoBackupFilesDir().getAbsolutePath().getBytes(UTF_8),
                        "Di che colore è il cerchio? Rispondi con una sola parola.".getBytes(UTF_8),
                        null,null,pixels,320,320,i==1,12),UTF_8);
                    if(partial.trim().replace(".","").equalsIgnoreCase(colors[i]))hits++;
                    report.append("\n\n").append(phase).append(" · atteso ").append(colors[i])
                        .append(" · letto ").append(partial).append("\n").append(stats);
                }
                report.append("\n\nColori corretti · ").append(hits).append("/2\n")
                    .append(Device.sample(this)).append("\nProva funzionale. Immagini diverse, tempi non confrontabili.");
                String result=report.toString();
                runOnUiThread(()->{
                    if(stopped||isFinishing()||isDestroyed())return;
                    status.setText("Controllo terminato");
                    new AlertDialog.Builder(this).setTitle("Vista e impulsi").setMessage(result)
                        .setNegativeButton("Chiudi",null).setPositiveButton("Copia rapporto",(d,w)->
                            getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("Shinkei 0.35",result))).show();
                });
            }finally{partial="";testing=false;}
        });
    }
    private void ask(){
        if(!ready(0)){files.setVisibility(View.VISIBLE);scroll.scrollTo(0,0);status.setText("Importa prima il modello Q4_K_M");return;}
        final Bitmap pic=image;
        String raw=input.getText().toString().trim();
        if(raw.isEmpty()&&pic==null){input.requestFocus();return;}
        final String q=raw.isEmpty()?"Descrivi questa immagine in italiano.":raw;
        final boolean events=pulse.isChecked();
        final byte[] before=turns.column(0),old=turns.column(1);
        ((android.view.inputmethod.InputMethodManager)getSystemService(INPUT_METHOD_SERVICE)).hideSoftInputFromWindow(input.getWindowToken(),0);
        files.setVisibility(View.GONE);
        history.setText(turns.display(q));
        reply.setText("");partial="";waiting=true;bottom();
        submit(pic==null?"Leggo il testo…":"Analizzo la foto sul dispositivo…",()->{
            if(pic!=null || Device.headroom(this)<768)release();
            guard=Device.protection(this);guard.beforeOpen();
            int w=0,h=0;byte[] rgb=null;
            if(pic!=null){
                w=pic.getWidth();h=pic.getHeight();int[] argb=new int[w*h];
                pic.getPixels(argb,0,w,0,0,w,h);rgb=new byte[w*h*3];int k=0;
                for(int color:argb){rgb[k++]=(byte)(color>>16);rgb[k++]=(byte)(color>>8);rgb[k++]=(byte)color;}
            }
            guard.begin(System.nanoTime());cancel(false);if(stopped)return;
            byte[] dir=getNoBackupFilesDir().getAbsolutePath().getBytes(UTF_8);
            String summary;
            try {
                summary=(events?"Impulsi · ":"Denso · ")+new String(
                    generate(dir,q.getBytes(UTF_8),before,old,rgb,w,h,events,768),UTF_8);
            } catch(IllegalStateException ex) {
                if(stopped || !"EMPTY_GENERATION".equals(ex.getMessage()))throw ex;
                // Retry a blank model stop once. Never restart on resource guards.
                guard.beforeOpen();guard.begin(System.nanoTime());
                if(stopped)return;
                String retry=q+"\nRispondi brevemente. Se manca un dettaglio, chiedilo.";
                try {
                    summary="Secondo tentativo · denso · "+new String(
                        generate(dir,retry.getBytes(UTF_8),before,old,rgb,w,h,false,768),UTF_8);
                }catch(IllegalStateException fail){
                    if(!"EMPTY_GENERATION".equals(fail.getMessage()))throw fail;
                    throw new IllegalStateException("Due risposte vuote dal modello. Prova a riformulare la domanda.");
                }
            }
            final String stats=summary;
            String done=partial;
            runOnUiThread(()->{
                if(stopped)return;
                if(done.trim().isEmpty()){status.setText("Risposta illeggibile. Riprova.");return;}
                turns.add(q,done);input.setText("");
                status.setText(stats);bottom();});
        });
    }
    private void stopWork(){stopWork("Interrotto con Stop");}
    private void stopWork(String reason){
        if(!running||stopped)return;
        interruption=reason;stopped=true;cancel(true);status.setText(reason+" · Attendi…");unload();
    }
    @Override protected void onStop(){stopWork("App in secondo piano");unload();super.onStop();}
    @Override public void onTrimMemory(int level){
        super.onTrimMemory(level);
        if(level>=TRIM_MEMORY_RUNNING_LOW && level!=TRIM_MEMORY_UI_HIDDEN){stopWork("Avviso RAM Android");unload();}
    }
}
