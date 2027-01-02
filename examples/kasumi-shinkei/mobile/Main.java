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
import android.provider.OpenableColumns;
import android.view.*;
import android.view.inputmethod.InputMethodManager;
import android.widget.*;
import java.io.*;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class Main extends Activity {
    private static final ExecutorService worker=Executors.newSingleThreadExecutor();
    private static final int PAPER=0xfff9f7fe, MUTED=0xffb8b4c9, LILAC=0xffd0baff,
        DARK=0xff15131d, PANEL=0xff24212f, GREEN=0xff98e8c1;
    private static final int[] THREADS={Policy.AUTO,4,5,6,1,2,3,8};
    private enum Mode { CHAT, ORIGINAL, INT8, HEAD, ABILITY, LORA_COMPARE, STYLE_COMPARE, COMPLETE, SHORT, LEGACY }
    private Policy adaptive=new Policy();
    private Button accelerator,placement,weights,style,ability;
    private Button lora;
    private boolean loraEnabled,hasLoraAsset;
    private int loraAmount;
    private String instructions;
    private int chatWeights;
    private static final String[] PROFILES={"A · Originale","B · INT8 locale","C · INT8 solo uscita",
            "D · INT8 denso · livelli 3 e 4","E · Impulsi INT8 · livelli 3 e 4",
            "F · Q4 denso","G · Impulsi Q4 · 36 livelli"};
    private boolean preferFast;
    private boolean vulkan;
    private final Engine engine=new Engine();
    private final Conversation.Sessions sessions=new Conversation.Sessions();
    private boolean scene;
    private Bpe bpe;
    private volatile boolean stopped,foreground,inProbe;
    private volatile int pauses,memoryWarnings;
    private int interruptions() { return pauses+memoryWarnings; }

    @Override public void onResume() {
        super.onResume();
        foreground=true;
    }
    @Override public void onPause() {
        foreground=false;
        pauses++;
        stopProbe("Prova sospesa · app in pausa");
        if (inProbe) engine.stop();
        super.onPause();
    }
    private int headroom() {
        return foreground && !stopped ? Device.headroom(this) : -1;
    }
    private ProbeClient probeClient;
    private void stopProbe(String reason) {
        if (probeClient!=null) probeClient.cancel(reason);
    }
    private boolean running,fast;
    private int threads;
    private Uri model,checked;
    private SharedPreferences prefs;
    private LinearLayout feed;
    private ScrollView scroll;
    private EditText prompt;
    private TextView status,meters,storage;
    private Button export,select,send,direct,reason,cores,bench,gates,light,layers,enn,clear;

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
        refreshLora();
    }

    @Override public void onCreate(Bundle bundle) {
        super.onCreate(bundle);
        if (!Engine.available) {
            TextView problem=label("Shinkei Lab 0.30\nLibreria ARM64 non caricata. Il GGUF resta invariato.",17,PAPER);
            problem.setPadding(dp(20),dp(64),dp(20),dp(20));
            problem.setBackgroundColor(DARK);
            setContentView(problem);
            return;
        }
        engine.protect(Device.protection(this));
        prefs=getPreferences(MODE_PRIVATE);
        compactChat=prefs.getBoolean("compact19",false);
        wideChat=prefs.getBoolean("wide27",true);
        instructions=prefs.getString("style09",Conversation.FREE);
        scene=prefs.getBoolean("scene11",false);
        try {
            hasLoraAsset=java.util.Arrays.asList(getAssets().list("")).contains(OutputLora.ASSET);
        } catch (IOException ignored) { hasLoraAsset=false; }
        readLoraSettings();
        String saved=prefs.getString("model",null);
        if (saved!=null) model=Uri.parse(saved);
        privateChat=model!=null && prefs.getBoolean(PRIVATE,false) && ModelCopy.target(getNoBackupFilesDir()).isFile();
        if (bundle!=null) pendingParts=bundle.getParcelableArrayList("pendingParts");
        threads=prefs.getInt("profile04",5);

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
        add(feed,label("Lab 0.31   /   Offline",13,LILAC),2);
        add(feed,label(Device.hardware(this),12,MUTED),2);
        Button vision=button("Qwen3.5   ·   4B   /   Chat e immagini");
        paint(vision,true);
        vision.setOnClickListener(v->{
            if (running) { Toast.makeText(this,"Attendi la fine della prova",Toast.LENGTH_SHORT).show(); return; }
            busy();
            send.setEnabled(false);
            worker.execute(()->{
                engine.close();
                runOnUiThread(()->{
                    if (isFinishing() || isDestroyed()) return;
                    idle();
                    if (foreground) startActivity(new Intent(this,Vision.class));
                });
            });
        });
        add(feed,vision,14);
        add(feed,label("SpikingBrain 2.0   ·   5B   /   Lab 0.30",14,LILAC),18);
        select=button("Importa modello 5B");
        add(feed,select,14);
        export=button("Esporta GGUF");
        export.setOnClickListener(v->saveAs(EXPORT));
        add(feed,export,8);
        storage=label("",13,MUTED); add(feed,storage,6);
        memory=button("Memoria · GGUF");
        memory.setOnClickListener(v->memoryMenu());
        add(feed,memory,8);
        meters=label("",13,GREEN);
        add(feed,meters,10);
        LinearLayout tests=box(LinearLayout.HORIZONTAL);
        cores=button(Policy.label(threads)); bench=button("Benchmark");
        cell(tests,cores,1); cell(tests,bench,1); add(feed,tests,10);
        gates=button("F / G · Impulsi Q4");
        paint(gates,true);
        gates.setOnClickListener(v->showGateTest());
        add(feed,gates,8);
        light=button("Cache leggera · B / C / D");
        light.setOnClickListener(v->launchLayers(ProbeService.LIGHT));
        add(feed,light,8);
        enn=button("Test impulsi · CPU / enn");
        add(feed,enn,8);
        enn.setOnClickListener(v->{
            String[] options={"B/C · impulsi INT8 · 1 × 32 token",
                    "A/B/C · Q6_K diretto · 6 × 32 token",
                    "Solo CPU · gruppi attivi","Breve · CPU + enn su matrice piccola",
                    "Graduale · FC fino a 512 × 4.096"};
            int[] profiles={ProbeService.PAIRED,ProbeService.STRIPES,AcceleratorTest.CPU,
                    AcceleratorTest.SHORT,AcceleratorTest.GRADUAL};
            int[] choice={0};
            new AlertDialog.Builder(this).setTitle("Test isolato · 0.30")
                .setSingleChoiceItems(options,choice[0],(dialog,index)->choice[0]=index)
                .setNegativeButton("Annulla",null)
                .setPositiveButton("Avvia",(dialog,which)->launchLayers(profiles[choice[0]])).show();
        });
        Button diagnosis=button("Diagnosi chiusure");
        add(feed,diagnosis,6);
        diagnosis.setOnClickListener(v->{
            if (running) return;
            worker.execute(()->{
                String history=ProbeHistory.read(this);
                runOnUiThread(()->{
                    if (isFinishing() || isDestroyed() || running) return;
                    new AlertDialog.Builder(this).setTitle("Chiusure recenti · 48 ore")
                        .setMessage(history)
                        .setPositiveButton("Chiudi",null)
                        .setNeutralButton("Copia",(dialog,which)->getSystemService(ClipboardManager.class)
                            .setPrimaryClip(ClipData.newPlainText("Shinkei Lab",history))).show();
                });
            });
        });
        layers=button("Impulsi · 36 livelli");
        add(feed,layers,6);
        layers.setOnClickListener(v->new AlertDialog.Builder(this)
                .setTitle("Impulsi · 36 livelli")
                .setMessage("Due prove da 32 token su CPU a 5 thread, poi il confronto dei calcoli su campioni reali. "
                    +"Il test usa il GGUF originale e lascia invariata la chat.\n\n"
                    +"Tieni Kasumi in primo piano e scollega il caricatore per stimare il consumo del telefono.")
                .setNegativeButton("Annulla",null)
                .setPositiveButton("Avvia",(dialog,which)->launchLayers(ProbeService.LAYERS)).show());
        LinearLayout advanced=box(LinearLayout.HORIZONTAL);
        placement=button("Core · Android");
        accelerator=button("Vulkan · Spento");
        cell(advanced,placement,1); cell(advanced,accelerator,1); add(feed,advanced,6);
        LinearLayout styles=box(LinearLayout.HORIZONTAL);
        style=button("Stile · "+styleName());
        paint(style,scene);
        ability=button("Test capacità");
        cell(styles,style,1); cell(styles,ability,1); add(feed,styles,6);
        style.setOnClickListener(v->chooseStyle());
        ability.setOnClickListener(v->{
            if (vulkan || threads==Policy.AUTO) {
                status.setText("Per il test scegli thread fissi e spegni Vulkan.");
                return;
            }
            String name=!scene && Conversation.FREE.equals(instructions) ? "Libera" : "Originale";
            new AlertDialog.Builder(this).setTitle("Sei domande in italiano")
                .setMessage(PROFILES[chatWeights]+" · Fast · "+name+
                    "\nOgni domanda parte da zero. La prova verifica anche il formato. La chat e le istruzioni personali restano escluse.")
                .setPositiveButton("Avvia",(dialog,w)->launch(null,Mode.ABILITY))
                .setNegativeButton("Annulla",null).show();
        });
        lora=button("LoRA IT · Spento");
        if (hasLoraAsset) {
            add(feed,lora,6);
            lora.setOnClickListener(v->chooseLora());
        }
        weights=button("Chat · "+PROFILES[0]);
        add(feed,weights,6);
        weights.setOnClickListener(v->new AlertDialog.Builder(this).setTitle("Pesi per chat e test capacità")
            .setSingleChoiceItems(PROFILES,chatWeights,(dialog,index)->{
                dialog.dismiss();
                if (index==chatWeights) return;
                if (index==0) { setWeights(0); return; }
                if (vulkan) { status.setText("Spegni Vulkan per usare questo profilo."); return; }
                if (index>=5) {
                    String detail=index==6 ? "Dal secondo token, in tutti i 36 livelli, una soglia decide quali righe FFN calcolare. Anche segnali deboli possono andare persi." :
                            "Calcolo tutte le righe con gli stessi pesi di G. Serve come riferimento per gli impulsi.";
                    new AlertDialog.Builder(this).setTitle(PROFILES[index])
                            .setMessage(detail+"\n\nF e G comprimono 99 matrici fin dal prompt. Le risposte possono cambiare. Velocità da verificare sul telefono."+
                                "\n\nAl primo uso creo una cache condivisa da 886,5 MiB. Servono 951 MiB liberi. Il GGUF resta intatto. Tieni aperta l’app durante la conversione."+
                                "\n\nCPU · FP32 · LoRA in pausa. Scelta valida per questa sessione. Tieni premuto il pulsante del profilo per eliminare la cache.")
                            .setPositiveButton("Attiva",(d,w)->setWeights(index)).setNegativeButton("Annulla",null).show();
                    return;
                }
                if (index>=3) {
                    String detail=index==4 ? "Dal secondo token salto i gruppi di quattro attivazioni INT8 tutte nulle. " :
                            "Dal secondo token calcolo tutti i gruppi, anche quelli inattivi. ";
                    new AlertDialog.Builder(this).setTitle(PROFILES[index])
                            .setMessage(detail+"Solo due proiezioni FFN su CPU. D ed E usano gli stessi pesi INT8. "+
                                "Le risposte possono cambiare rispetto ad A. Velocità da verificare. "+
                                "Circa 48 MiB extra in RAM. Prompt 8/4/2 e stato FP32. LoRA in pausa. "+
                                "La scelta vale per la sessione.")
                            .setPositiveButton("Attiva",(d,w)->setWeights(index)).setNegativeButton("Annulla",null).show();
                    return;
                }
                new AlertDialog.Builder(this).setTitle(PROFILES[index])
                    .setMessage((index==2 ? "C usa INT8 solo per l’uscita. " : "B cambia anche quattro matrici interne. ")+
                        "Le risposte possono cambiare. B e C condividono una cache locale di 472 MiB. Il GGUF resta intatto. La scelta vale per la sessione.")
                    .setPositiveButton("Attiva",(d,w)->setWeights(index)).setNegativeButton("Annulla",null).show();
            }).setNegativeButton("Annulla",null).show());
        weights.setOnLongClickListener(v->{
            new AlertDialog.Builder(this).setTitle("Elimina una cache locale")
                .setMessage("Puoi ricrearla dal GGUF. Tornerai al profilo A.")
                .setPositiveButton("Q4 · F e G",(d,w)->removeLocalWeights(true))
                .setNeutralButton("INT8 · B e C",(d,w)->removeLocalWeights(false))
                .setNegativeButton("Annulla",null).show();
            return true;
        });
        placement.setOnClickListener(v->{
            if (preferFast) { setPlacement(false); return; }
            new AlertDialog.Builder(this).setTitle("Preferisci i core veloci")
                .setMessage("Prova a usare i core più veloci tra quelli disponibili. Può aumentare il consumo. Se il telefono lo impedisce, decide Android. La scelta vale per questa sessione.")
                .setNegativeButton("Annulla",null).setPositiveButton("Attiva",(d,w)->setPlacement(true)).show();
        });
        add(feed,label("Fast risponde subito. Think elabora più a lungo. Da Stile puoi aprire una scena con memoria separata.",13,MUTED),12);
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
            resetChat(); prompt.setText(""); status.setText("Chat e scena azzerate");
        });
        cores.setOnClickListener(v->pickThreads());
        accelerator.setOnClickListener(v->{
            if (vulkan) { setGpu(false); return; }
            if (chatWeights!=0) { status.setText("Scegli i pesi originali per usare Vulkan."); return; }
            new AlertDialog.Builder(this).setTitle("Prova Vulkan")
                .setMessage("La GPU calcola il livello di uscita e seleziona il token. Occorrono circa 305 MiB in più e la velocità può diminuire. Al primo token confronto il risultato con la CPU. La prova si disattiva riaprendo l’app.")
                .setNegativeButton("Annulla",null).setPositiveButton("Attiva",(d,w)->setGpu(true)).show();
        });
        bench.setOnClickListener(v->{
            String[] options={"A · Originale · 3 × 32 + 128","B · INT8 locale · 3 × 32 + 128",
                    "C · INT8 solo uscita · 3 × 32 + 128",
                    "Completo · Originale + test impulsi",
                    "Breve · 3 × 32 token","Cache 0.4 · 3 × 32 token",
                    "Cache completa · 0.23 / 0.26 · CPU 5 · 4 × 16",
                    "F / G · Impulsi Q4 · 4 × 16"};
            Mode[] modes={Mode.ORIGINAL,Mode.INT8,Mode.HEAD,Mode.COMPLETE,Mode.SHORT,Mode.LEGACY};
            String group="lab026-"+threads+"-"+preferFast+"-";
            long a=prefs.getLong(group+"A-at",0), c=prefs.getLong(group+"C-at",0);
            boolean nextC=a>c && TrialDigest.recent(a,System.currentTimeMillis());
            int[] choice={threads==Policy.AUTO || vulkan ? 3 : nextC ? 2 : 0};
            new AlertDialog.Builder(this).setTitle("Benchmark · "+Policy.label(threads))
                .setSingleChoiceItems(options,choice[0],(dialog,index)->choice[0]=index)
                .setNegativeButton("Annulla",null)
                .setPositiveButton("Avvia",(dialog,w)->{
                    if (choice[0]==modes.length+1) {
                        showGateTest();
                        return;
                    }
                    if (choice[0]==modes.length) {
                        launchLayers(ProbeService.WINDOW);
                        return;
                    }
                    if (choice[0]<3 && (vulkan || threads==Policy.AUTO)) {
                        status.setText("Per il confronto scegli thread fissi e spegni Vulkan.");
                        return;
                    }
                    launch(null,modes[choice[0]]);
                }).show();
        });
        add(feed,label("Ritrovi l’ultima prova F / G in Memoria. Cache su disco · B e C 472 MiB · F e G 887 MiB. Tieni premuto il pulsante del profilo per eliminarle.",12,MUTED),10);
        select.setOnClickListener(v->startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT)
            .putExtra(Intent.EXTRA_LOCAL_ONLY,true).putExtra(Intent.EXTRA_ALLOW_MULTIPLE,true).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*")
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION|Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION),PICK));
        send.setOnClickListener(v->{
            if (running) {
                stopped=true; engine.stop(); send.setEnabled(false); status.setText("Arresto…");
                stopProbe("Interrotto con Stop");
                return;
            }
            String q=prompt.getText().toString().trim();
            if (q.isEmpty()) { prompt.setError("Scrivi una domanda."); return; }
            launch(q,Mode.CHAT);
        });
        ready();
        String previous=prefs.getString(ProbeClient.PENDING,null);
        if (previous!=null) {
            TextView output=label("",14,PAPER),note=label("",13,MUTED);
            output.setTextIsSelectable(true);
            add(feed,output,14); add(feed,note,6);
            showReport(output,note,"Shinkei Lab 0.30 · Prova precedente interrotta\n"+previous,
                    "Risultati recuperati. Nessun riavvio automatico.");
            SharedPreferences.Editor restore=prefs.edit().remove(ProbeClient.PENDING);
            if (previous.contains("Shinkei Lab 0.30 · F / G")) restore.putString(LAST_GATE,previous);
            restore.apply();
        }
        worker.execute(this::sample);
    }

    private int controls;
    private void resetChat() {
        if (feed.getChildCount()>controls) feed.removeViews(controls,feed.getChildCount()-controls);
        worker.execute(sessions::clear);
        scroll.scrollTo(0,0);
    }
    private void setPlacement(boolean enabled) {
        preferFast=enabled;
        paint(placement,enabled);
        placement.setText(enabled ? "Core · Veloci" : "Core · Android");
    }
    private String regularName() {
        return instructions.isEmpty() ? "Originale" : Conversation.FREE.equals(instructions) ? "Libera" : "Personale";
    }

    private String styleName() { return scene ? "Scena" : regularName(); }

    private String loraKey() { return scene ? "scene11IT01" : "loraIT01"; }

    private void readLoraSettings() {
        loraEnabled=hasLoraAsset && prefs.getBoolean(loraKey(),false);
        int level=prefs.getInt(loraKey()+"level",scene ? 100 : 50);
        loraAmount=Math.max(0,Math.min(100,level));
    }

    private void switchScene(boolean active) {
        scene=active;
        prefs.edit().putBoolean("scene11",active).apply();
        readLoraSettings();
        refreshLora();
        if (!loraEnabled || loraAmount==0) worker.execute(engine::releaseLora);
        paint(style,active);
        style.setText("Stile · "+styleName());
        status.setText(active ? "Scena · Memoria separata dalla chat" : "Chat · "+regularName());
    }

    private void setStyle(String value) {
        instructions=value.trim();
        prefs.edit().putString("style09",instructions).apply();
        switchScene(false);
    }

    private void chooseStyle() {
        new AlertDialog.Builder(this).setTitle("Stile della chat")
            .setItems(new String[]{scene ? "Torna alla chat · "+regularName() : "Scena · in prima persona",
                "Libera · linguaggio diretto","Originale · nessuna istruzione","Personalizza…"},(dlg,i)->{
                if (i==0) {
                    if (scene) { switchScene(false); return; }
                    new AlertDialog.Builder(this).setTitle("Scena")
                        .setMessage(Conversation.SCENE+"\n\nScena ha una memoria e un controllo LoRA separati. Torna alla chat da Stile. Nuova chat azzera entrambe le memorie.")
                        .setPositiveButton("Attiva",(d,w)->switchScene(true))
                        .setNegativeButton("Annulla",null).show();
                    return;
                }
                if (i<3) { setStyle(i==1 ? Conversation.FREE : ""); return; }
                EditText input=new EditText(this);
                input.setFilters(new android.text.InputFilter[]{new android.text.InputFilter.LengthFilter(600)});
                input.setMinLines(3); input.setMaxLines(6); input.setGravity(Gravity.TOP|Gravity.START);
                input.setText(instructions);
                input.setHint("Come vuoi che risponda Kasumi?");
                new AlertDialog.Builder(this).setTitle("Istruzioni locali")
                    .setMessage("Fino a 600 caratteri. Il testo vuoto ripristina Originale. Libera cambia il tono, ma il modello può ancora rifiutare.")
                    .setView(input).setNegativeButton("Annulla",null)
                    .setPositiveButton("Salva",(dialog,w)->setStyle(input.getText().toString())).show();
            }).setNegativeButton("Annulla",null).show();
    }

    private boolean supportsLora() { return fast && !vulkan && chatWeights==0; }

    private void refreshLora() {
        if (!hasLoraAsset || lora==null) return;
        boolean active=loraEnabled && supportsLora() && loraAmount>0;
        paint(lora,active);
        String value=!loraEnabled ? "Spento" : !supportsLora() ? "In pausa" :
                loraAmount==0 ? "0,00 · Originale" : OutputLora.label(loraAmount);
        lora.setText("LoRA IT 0.1 · "+value);
    }

    private void chooseLora() {
        ScrollView scrollBox=new ScrollView(this);
        LinearLayout body=box(LinearLayout.VERTICAL);
        body.setPadding(dp(22),dp(8),dp(22),dp(6));
        scrollBox.addView(body);
        Switch enabled=new Switch(this);
        enabled.setChecked(loraEnabled);
        enabled.setText(scene ? "Attiva in Scena" : "Attiva nella chat");
        enabled.setTextSize(16); enabled.setTextColor(PAPER);
        enabled.setMinHeight(dp(48)); add(body,enabled,0);
        TextView amount=label("Intensità · "+OutputLora.label(loraAmount),17,GREEN);
        add(body,amount,8);
        SeekBar scale=new SeekBar(this);
        scale.setContentDescription("Intensità LoRA da zero a uno");
        scale.setMax(100); scale.setProgress(loraAmount); scale.setMinimumHeight(dp(44));
        scale.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            public void onProgressChanged(SeekBar s,int n,boolean user) {
                amount.setText("Intensità · "+OutputLora.label(n));
            }
            public void onStartTrackingTouch(SeekBar s) {}
            public void onStopTrackingTouch(SeekBar s) {}
        });
        add(body,scale,3);
        LinearLayout presets=box(LinearLayout.HORIZONTAL);
        for (int n:new int[]{0,50,100}) {
            Button preset=button(OutputLora.label(n));
            preset.setOnClickListener(v->scale.setProgress(n)); cell(presets,preset,1);
        }
        add(body,presets,0);
        add(body,label("A zero usi il modello originale. Scena e chat salvano intensità separate. A valori alti possono comparire frasi intime fuori contesto.",14,MUTED),12);
        add(body,label(supportsLora() ? "Fast · CPU · A originale. I benchmark e il Test capacità escludono il LoRA." :
            "In pausa. Scegli Fast, CPU con Vulkan spento e A originale per usare il LoRA.",14,supportsLora() ? GREEN : LILAC),8);
        Button compare=button("Confronta 0 · 0,5 · 1  /  "+styleName());
        add(body,compare,16);
        boolean available=supportsLora() && model!=null && prompt.getText().toString().trim().length()>0;
        compare.setEnabled(available); compare.setAlpha(available ? 1f : .52f);
        Button styles=button("Confronta Libera e Scena");
        add(body,styles,6);
        styles.setEnabled(available); styles.setAlpha(available ? 1f : .52f);
        add(body,label("Scrivi il messaggio senza inviarlo. Il primo test varia il LoRA nello stile attivo. Il secondo prova entrambi gli stili all’intensità del cursore, anche a interruttore spento. Ogni risposta parte da zero, fino a 96 token. Le impostazioni e la chat restano invariate.",13,MUTED),7);
        AlertDialog dialog=new AlertDialog.Builder(this).setTitle("LoRA IT 0.1 · "+styleName())
            .setView(scrollBox).setNegativeButton("Annulla",null)
            .setPositiveButton("Salva",(dlg,w)->{
                loraEnabled=enabled.isChecked();
                loraAmount=scale.getProgress();
                prefs.edit().putBoolean(loraKey(),loraEnabled).putInt(loraKey()+"level",loraAmount).apply();
                refreshLora();
                if (!loraEnabled || loraAmount==0) worker.execute(engine::releaseLora);
                status.setText(lora.getText()+" · Cronologia invariata");
            }).create();
        compare.setOnClickListener(v->{ dialog.dismiss(); launch(null,Mode.LORA_COMPARE); });
        styles.setOnClickListener(v->{ dialog.dismiss(); launch(null,Mode.STYLE_COMPARE,scale.getProgress()); });
        dialog.show();
    }

    private void setWeights(int profile) {
        chatWeights=profile;
        refreshMemory();
        refreshLora();
        paint(weights,profile!=0);
        weights.setText("Chat · "+PROFILES[profile]);
        worker.execute(()->{ engine.close(); adaptive=new Policy(); });
    }

    private void removeLocalWeights(boolean q4) {
        setWeights(0);
        busy();
        worker.execute(()->{
            try {
                File target=LocalWeights.cache(getNoBackupFilesDir(),expected(),q4);
                java.nio.file.Files.deleteIfExists(new File(target.getPath()+".partial").toPath());
                boolean removed=java.nio.file.Files.deleteIfExists(target.toPath());
                progress((removed ? "Cache eliminata · " : "Nessuna cache · ")+(q4 ? "Q4" : "INT8"));
            } catch (IOException e) { progress("Eliminazione non riuscita"); }
            finally { finishWork(); }
        });
    }

    private void setGpu(boolean enabled) {
        vulkan=enabled;
        refreshMemory();
        refreshLora();
        paint(accelerator,enabled);
        accelerator.setText(enabled ? "Vulkan · Attivo" : "Vulkan · Spento");
        worker.execute(()->{ engine.close(); adaptive=new Policy(); });
    }

    private void pickThreads() {
        String[] options=new String[THREADS.length];
        int current=0;
        for (int i=0;i<THREADS.length;i++) {
            options[i]=THREADS[i]==0 ? "Auto · 4–6 thread" : Policy.label(THREADS[i]);
            if (THREADS[i]==threads) current=i;
        }
        new AlertDialog.Builder(this).setTitle("Profilo CPU").setSingleChoiceItems(options,current,(d,i)->{
            threads=THREADS[i]; cores.setText(Policy.label(threads));
            worker.execute(()->adaptive=new Policy());
            prefs.edit().putInt("profile04",threads).apply(); d.dismiss();
        }).show();
    }
    private void ready() {
        if (controls==0) controls=feed.getChildCount();
        select.setText(model==null ? "Apri il modello GGUF" : "Modello selezionato  ·  Cambia");
        paint(select,model==null);
        boolean legacy=privateModel().isFile() && (model==null || "file".equals(model.getScheme()));
        export.setVisibility(legacy ? View.VISIBLE : View.GONE);
        storage.setText(legacy ? "Copia privata della 0.2. Esportala in Documenti per riutilizzarla anche dopo la disinstallazione." :
                        model==null ? "Hai già Shinkei? Seleziona il file .gguf in Documenti. Viene usato direttamente, senza copiarlo." :
                        "Modello esterno · Conserva il GGUF sul telefono.");
        status.setText(model==null ? "Puoi anche selezionare le 7 parti insieme." :
                       "Pronta · Verifica al primo utilizzo");
        idle();
    }
    private void busy() {
        stopped=false; running=true; memory.setEnabled(false);
        for (View v:new View[]{style,ability,lora,weights,placement,accelerator,export,select,clear,cores,bench,gates,light,layers,enn,direct,reason,prompt}) v.setEnabled(false);
        send.setText("Stop"); send.setEnabled(true); send.setAlpha(1);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
    private void refreshMemory() {
        memory.setText((privateChat ? "Memoria · Copia privata" : "Memoria · GGUF")+
                (compactChat ? (vulkan || chatWeights!=0 ? " · FP16 in pausa" : " · FP16") : ""));
    }
    private void idle() {
        running=false;
        refreshMemory();
        memory.setEnabled(model!=null || prefs.contains(LAST) || prefs.contains(LAST_GATE) || ModelCopy.target(getNoBackupFilesDir()).isFile()
                || ModelCopy.staging(getNoBackupFilesDir()).isFile());
        for (View v:new View[]{style,ability,lora,weights,placement,accelerator,export,select,clear,cores,direct,reason,prompt}) v.setEnabled(true);
        send.setEnabled(model!=null); send.setAlpha(model==null ? 0.5f : 1f);
        ability.setEnabled(model!=null); ability.setAlpha(model==null ? 0.5f : 1f);
        enn.setEnabled(model!=null); enn.setAlpha(model==null ? 0.5f : 1f);
        layers.setEnabled(model!=null); layers.setAlpha(model==null ? 0.5f : 1f);
        light.setEnabled(true);
        gates.setEnabled(model!=null); gates.setAlpha(model==null ? 0.5f : 1f);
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
    private static final int PICK=1, JOIN=2, EXPORT=3;
    private static final String NAME="Kasumi-Shinkei-Think-5B-Q4K.gguf";
    private ArrayList<Uri> pendingParts;

    private File privateModel() { return new File(getFilesDir(),"think.gguf"); }

    private void saveAs(int request) {
        Intent save=new Intent(Intent.ACTION_CREATE_DOCUMENT)
            .addCategory(Intent.CATEGORY_OPENABLE).setType("application/octet-stream")
            .putExtra(Intent.EXTRA_LOCAL_ONLY,true).putExtra(Intent.EXTRA_TITLE,NAME)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION|Intent.FLAG_GRANT_WRITE_URI_PERMISSION|
                      Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        startActivityForResult(save,request);
    }

    @Override protected void onSaveInstanceState(Bundle state) {
        super.onSaveInstanceState(state);
        if (pendingParts!=null) state.putParcelableArrayList("pendingParts",pendingParts);
    }

    @Override protected void onActivityResult(int request,int result,Intent data) {
        super.onActivityResult(request,result,data);
        if (running) return;
        ArrayList<Uri> parts=pendingParts;
        pendingParts=null;
        if (result!=RESULT_OK || data==null) {
            if (request==JOIN || request==EXPORT) status.setText("Salvataggio annullato. Modello invariato.");
            return;
        }
        ClipData clip=data.getClipData();
        if (request==PICK && clip!=null && clip.getItemCount()>1) {
            if (clip.getItemCount()!=7) { status.setText("Seleziona tutte e 7 le parti insieme."); return; }
            ArrayList<Uri> selected=new ArrayList<>();
            for (int i=0;i<7;i++) {
                Uri part=clip.getItemAt(i).getUri();
                if (part==null || !"content".equals(part.getScheme()) || selected.contains(part)) {
                    status.setText("Scegli sette parti diverse."); return;
                }
                selected.add(part);
            }
            new AlertDialog.Builder(this).setTitle("Crea un solo modello")
                .setMessage("Salva il GGUF in Documenti sul telefono. Servono 3,71 GB liberi. Dopo la verifica potrai riusarlo anche con una nuova installazione.")
                .setNegativeButton("Annulla",null)
                .setPositiveButton("Salva GGUF",(d,w)->{ pendingParts=selected; saveAs(JOIN); }).show();
            return;
        }
        Uri uri=data.getData();
        if (uri==null && clip!=null && clip.getItemCount()==1) uri=clip.getItemAt(0).getUri();
        if (uri==null || !"content".equals(uri.getScheme())) return;
        if (request!=PICK && request!=JOIN && request!=EXPORT) return;
        if (request==JOIN && (parts==null || parts.size()!=7 || parts.contains(uri))) {
            status.setText("Riseleziona le sette parti."); return;
        }
        if (request!=PICK && uri.equals(model)) { status.setText("Scegli un nuovo file."); return; }
        final Uri target=uri;
        busy(); status.setText("Preparazione…");
        worker.execute(()->importModel(request,target,parts));
    }

    private String expected() throws IOException {
        try (BufferedReader r=new BufferedReader(new InputStreamReader(getAssets().open("model.sha256")))) {
            return r.readLine().trim();
        }
    }

    private long size() throws IOException {
        try (DataInputStream in=new DataInputStream(getAssets().open("model.size"))) {
            return in.readLong();
        }
    }

    private List<Parts.Source> sources(ArrayList<Uri> selected) throws IOException {
        Map<Integer,Parts.Source> inputs=new HashMap<>();
        for (Uri part:selected) {
            try (Cursor c=getContentResolver().query(part,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)) {
                if (c==null || !c.moveToFirst()) throw new IOException("Nome file mancante.");
                Parts.add(inputs,c.getString(0),()->getContentResolver().openInputStream(part));
            }
        }
        return Parts.ordered(inputs);
    }

    private Parts.Monitor monitor(String label,long length) {
        long[] last={-1};
        return total->{
            long percent=total*100/length;
            if (percent!=last[0]) { last[0]=percent; progress(label+" · "+percent+"%"); }
            return !stopped;
        };
    }

    private void verifyFile(Uri uri) throws Exception {
        long length=size();
        try (ParcelFileDescriptor file=getContentResolver().openFileDescriptor(uri,"r")) {
            if (file==null || file.getStatSize()!=length)
                throw new IOException("Seleziona il GGUF locale completo o tutte le 7 parti insieme.");
        }
        Parts.Source input=()->getContentResolver().openInputStream(uri);
        Parts.transfer(Collections.singletonList(input),null,length,expected(),monitor("Verifica GGUF",length));
    }

    private void verify() throws Exception {
        if (model.equals(checked)) return;
        verifyFile(model);
        if (!stopped) checked=model;
    }

    private void importModel(int request,Uri target,ArrayList<Uri> parts) {
        boolean created=false;
        try {
            if (request!=PICK) {
                List<Parts.Source> inputs;
                if (request==EXPORT) {
                    inputs=Collections.singletonList(()->new FileInputStream(privateModel()));
                } else inputs=sources(parts);
                long length=size();
                // ACTION_CREATE_DOCUMENT creates a new file. Refuse nonempty
                // destinations before writing and never delete any input.
                ParcelFileDescriptor fd=getContentResolver().openFileDescriptor(target,"rw");
                if (fd==null) throw new IOException("Scegli Documenti nella memoria interna.");
                try (ParcelFileDescriptor.AutoCloseOutputStream out=new ParcelFileDescriptor.AutoCloseOutputStream(fd)) {
                    if (fd.getStatSize()!=0) throw new IOException("Scegli un nuovo file locale vuoto.");
                    created=true;
                    Parts.transfer(inputs,out,length,expected(),monitor("Scrittura GGUF",length));
                    out.getFD().sync();
                }
            }
            // Read the saved bytes back before switching away from a working model.
            verifyFile(target);
            if (stopped) throw new InterruptedIOException("Annullato");
            created=false;
            boolean persisted=true;
            try { getContentResolver().takePersistableUriPermission(target,Intent.FLAG_GRANT_READ_URI_PERMISSION); }
            catch (SecurityException e) { persisted=false; }
            boolean saved=persisted && prefs.edit().putString("model",target.toString()).commit();
            engine.close();
            model=target; checked=target;
            privateChat=false;
            prefs.edit().remove(PRIVATE).remove(LAST).apply();
            String message=saved ? "GGUF verificato · Conserva questo file per le prossime versioni." :
                    "GGUF verificato · Riseleziona il file al prossimo avvio.";
            runOnUiThread(()->{
                resetChat(); ready(); status.setText(message);
            });
        } catch (Exception e) {
            String detail=stopped ? "Interrotto" : "Errore · "+e.getMessage();
            if (created) {
                // Only an empty document created by this request is eligible.
                try {
                    if (!android.provider.DocumentsContract.deleteDocument(getContentResolver(),target))
                        detail+=" · Elimina il GGUF incompleto.";
                } catch (Exception ignored) { detail+=" · Elimina il GGUF incompleto."; }
            }
            progress(detail);
        } finally { finishWork(); }
    }
    private void bottom() { scroll.post(()->scroll.fullScroll(View.FOCUS_DOWN)); }
    private void update(TextView view,String text) {
        runOnUiThread(()->{
            boolean follow=feed.getHeight()-scroll.getScrollY()-scroll.getHeight()<dp(80);
            view.setText(text);
            if (follow) bottom();
        });
    }
    private static final String PRIVATE="privateChat17", LAST="storage18", LAST_GATE="lastGate30";
    private Button memory;
    private boolean privateChat, privateChecked, enginePrivate, compactChat, wideChat;
    private void memoryMenu() {
        if (running) return;
        File dir=getNoBackupFilesDir();
        boolean exists=ModelCopy.target(dir).isFile();
        List<String> options=new ArrayList<>();
        List<Runnable> actions=new ArrayList<>();
        if (model!=null) {
            options.add(wideChat ? "Prompt A · Torna ai blocchi da 4" : "Prompt A · Attiva blocchi da 8, 4 e 2");
            actions.add(()->{
                wideChat=!wideChat;
                prefs.edit().putBoolean("wide27",wideChat).apply();
                worker.execute(()->{ engine.close(); adaptive=new Policy(); });
                status.setText(wideChat ? "Prompt 8, 4 e 2 · Chat CPU con pesi A e stato FP32" : "Prompt da 4 · Come nella 0.26");
                idle();
            });
            options.add(compactChat ? "Chat · Ripristina stato FP32" : "Chat · Riduci RAM di 130 MiB");
            actions.add(()->{
                if (compactChat) setCompact(false);
                else new AlertDialog.Builder(this).setTitle("Stato ricorrente FP16")
                    .setMessage("Risparmia 130 MiB nella chat su CPU con pesi A. Le risposte possono cambiare. "+
                        "Il modello, la cronologia e i benchmark originali restano invariati.")
                    .setPositiveButton("Attiva",(d,w)->setCompact(true))
                    .setNegativeButton("Annulla",null).show();
            });
            if (!exists) {
                options.add("Crea copia privata senza benchmark");
                actions.add(()->new AlertDialog.Builder(this).setTitle("Crea copia privata")
                    .setMessage("Servono circa 4 GiB liberi. Il documento originale resta intatto.")
                    .setPositiveButton("Crea",(d,w)->makeMirror()).setNegativeButton("Annulla",null).show());
            }
            if (exists || privateChat) {
                options.add(privateChat ? "Usa documento in chat" : "Usa copia privata in chat");
                actions.add(()->changeSource(!privateChat,false));
            }
        }
        if (prefs.contains("pressure19")) {
            options.add("Ultimo arresto preventivo");
            actions.add(()->new AlertDialog.Builder(this).setTitle("Protezione del motore")
                .setMessage(prefs.getString("pressure19","")).setPositiveButton("Chiudi",null).show());
        }
        if (prefs.contains(LAST_GATE)) {
            options.add("Ultima prova F / G");
            actions.add(()->{
                String last=prefs.getString(LAST_GATE,"");
                new AlertDialog.Builder(this).setTitle("Ultima prova F / G").setMessage(last)
                    .setPositiveButton("Copia",(d,w)->copyBrief(last)).setNegativeButton("Chiudi",null).show();
            });
        }
        if (prefs.contains(LAST)) {
            options.add("Ultimo riepilogo");
            actions.add(()->{
                String last=prefs.getString(LAST,"");
                new AlertDialog.Builder(this).setTitle("Ultima prova completata").setMessage(last)
                    .setPositiveButton("Copia",(d,w)->copyBrief(last)).setNegativeButton("Chiudi",null).show();
            });
        }
        if (exists || ModelCopy.staging(dir).isFile()) {
            options.add("Elimina copia privata");
            actions.add(()->new AlertDialog.Builder(this).setTitle("Eliminare la copia privata?")
                .setMessage("Il documento originale resterà intatto. La chat tornerà al documento.")
                .setPositiveButton("Elimina",(d,w)->changeSource(false,true)).setNegativeButton("Annulla",null).show());
        }
        new AlertDialog.Builder(this).setTitle(privateChat ? "Chat · Copia privata" : "Chat · Documento originale")
            .setItems(options.toArray(new String[0]),(d,w)->actions.get(w).run())
            .setNegativeButton("Chiudi",null).show();
    }
    private void setCompact(boolean value) {
        if (running) return;
        compactChat=value;
        prefs.edit().putBoolean("compact19",value).apply();
        worker.execute(()->{ engine.close(); adaptive=new Policy(); });
        status.setText(value ? "FP16 · solo chat CPU con pesi A" : "Stato originale FP32");
        idle();
    }
    private void makeMirror() {
        if (running || model==null) return;
        int events=interruptions();
        busy();
        worker.execute(()->{
            try {
                engine.close();
                Device.protection(this).beforeOpen();
                prepareMemory(events);
                progress("Copia verificata · sorgente chat invariata");
            } catch (Exception e) { progress("Copia sospesa · "+e.getMessage()); }
            finally { finishWork(); }
        });
    }
    private void copyBrief(String text) {
        getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("Shinkei 0.30",text));
    }
    private void verifyPrivate() throws Exception {
        File dir=getNoBackupFilesDir();
        if (privateChecked && ModelCopy.target(dir).length()==size()) return;
        privateChecked=false;
        ModelCopy.verify(dir,size(),expected(),()->stopped,this::progress);
        privateChecked=true;
    }
    private void changeSource(boolean useCopy,boolean delete) {
        if (running) return;
        busy();
        worker.execute(()->{
            try {
                engine.close();
                if (useCopy) verifyPrivate();
                else if (model!=null && (!delete || privateChat)) verify();
                if (stopped) return;
                privateChat=useCopy;
                prefs.edit().putBoolean(PRIVATE,useCopy).apply();
                if (delete) {
                    privateChecked=false;
                    ModelCopy.remove(getNoBackupFilesDir());
                }
                progress(delete ? "Copia privata eliminata" : useCopy ? "Copia privata attiva" : "Documento attivo");
            } catch (Exception e) { progress("Operazione non riuscita · "+e.getMessage()); }
            finally { finishWork(); }
        });
    }
    private void prepareMemory(int events) throws Exception {
        privateChecked=false;
        long[] lastThermal={System.nanoTime()};
        boolean created=ModelCopy.prepare(getNoBackupFilesDir(),()->getContentResolver().openInputStream(model),
            size(),expected(),()->{
                if (stopped || !foreground || events!=interruptions()) return true;
                long now=System.nanoTime();
                if (now-lastThermal[0]<500000000L) return false;
                lastThermal[0]=now;
                return Device.thermalLevel(this)>=3;
            },this::progress);
        privateChecked=true;
        if (created) checked=model;
        else verify();
    }

    private void showGateTest() {
        if (running || model==null) return;
        new AlertDialog.Builder(this).setTitle("F / G · Impulsi Q4")
            .setMessage("Prima misuro il tempo e le righe saltate su 36 livelli. Salvo il risultato, poi confronto il modello completo con e senza impulsi in quattro prove da 16 token.\n\n"+
                "Uso "+(privateChat ? "la copia privata" : "il documento selezionato")+" e la cache Q4. Per creare la cache servono 951 MiB liberi solo al primo utilizzo. Tieni aperta l’app durante la prova.")
            .setPositiveButton("Avvia",(d,v)->launchLayers(ProbeService.GATES))
            .setNegativeButton("Annulla",null).show();
    }

    private void launchLayers(int mode) {
        final boolean lite=mode==ProbeService.LIGHT;
        final boolean gateRun=mode==ProbeService.GATES, mirror=gateRun && privateChat;
        if (running || (!lite && model==null)) return;
        getSystemService(InputMethodManager.class).hideSoftInputFromWindow(prompt.getWindowToken(),0);
        busy();
        final int events=interruptions();
        TextView output=label(lite ? "Cache leggera · B / C / D" :
                mode==ProbeService.GATES ? "F / G · Impulsi Q4 · CPU 5 thread" :
                mode==ProbeService.WINDOW ? "Cache completa · 0.23 / 0.26" :
                mode==ProbeService.LAYERS ? "Impulsi · 36 livelli" :
                mode==ProbeService.PAIRED ? "B/C · stessi ingressi" :
                mode==ProbeService.STRIPES ? "Generazione A/B/C · Q6_K" :
                mode==AcceleratorTest.CPU ? "Test isolato · Solo CPU" : "Test isolato · CPU e acceleratore",14,PAPER);
        output.setTextIsSelectable(true); add(feed,output,14);
        TextView stats=label("",13,MUTED); add(feed,stats,6);
        bottom(); status.setText("Preparazione…");
        worker.execute(()->{
            try {
                engine.close();
                if (Device.thermalLevel(this)>=2 || headroom()<768)
                    throw new IOException("Riprova a telefono fresco e con più memoria disponibile.");
                if (mirror) verifyPrivate();
                else if (!lite) verify();
                if (stopped || !foreground || events!=interruptions()) throw new IOException("Preparazione interrotta");
                String before=sample();
                ParcelFileDescriptor fd=lite ? null : mirror ?
                        ParcelFileDescriptor.open(ModelCopy.target(getNoBackupFilesDir()),ParcelFileDescriptor.MODE_READ_ONLY) :
                        getContentResolver().openFileDescriptor(model,"r");
                if (!lite && fd==null) throw new IOException("GGUF non accessibile.");
                runOnUiThread(()->{
                    if (isDestroyed() || isFinishing() || stopped || !foreground || events!=interruptions()) {
                        try { if (fd!=null) fd.close(); } catch (IOException ignored) {}
                        if (!isDestroyed()) { status.setText("Preparazione interrotta"); finishWork(); }
                        return;
                    }
                    probeClient=new ProbeClient(this,prefs,fd,mode,this::progress,(report,summary,completed)->{
                        probeClient=null;
                        if (isDestroyed() || isFinishing()) return;
                        status.setText(completed ? "Prova terminata" : "Prova interrotta");
                        worker.execute(()->{
                            String source=gateRun ? (mirror ? "\nGGUF · copia privata" : "\nGGUF · documento") : "";
                            String full=report+source+"\n\nPrima del test\n"+before+"\nDopo la prova\n"+Device.sample(this)+
                                    "\n\nChiusure recenti · 48 ore\n"+ProbeHistory.read(this);
                            runOnUiThread(()->{
                                if (isDestroyed() || isFinishing()) return;
                                showReport(output,stats,full,completed ? "Chat invariata. Copia risultati include tutti i dettagli." :
                                        "Risultati parziali. Copia risultati include la diagnosi.",summary);
                                SharedPreferences.Editor saved=prefs.edit().remove(ProbeClient.PENDING);
                                if (gateRun) saved.putString(LAST_GATE,full);
                                saved.apply();
                                finishWork();
                            });
                        });
                    });
                    probeClient.start();
                });
            } catch (Exception e) {
                update(stats,stopped ? "Interrotto" : "Test non avviato · "+e.getMessage());
                progress("Test non avviato");
                finishWork();
            }
        });
    }

    private void launch(String question,Mode mode) { launch(question,mode,0); }
    private void launch(String question,Mode mode,int slider) {
        final boolean adaptiveCache=mode!=Mode.LEGACY;
        if (running || model==null) return;
        final boolean styles=mode==Mode.STYLE_COMPARE;
        final boolean comparison=mode==Mode.LORA_COMPARE || styles;
        final String draft=comparison ? prompt.getText().toString().trim() : "";
        if (comparison && (!supportsLora() || draft.isEmpty() || !hasLoraAsset)) return;
        getSystemService(InputMethodManager.class).hideSoftInputFromWindow(prompt.getWindowToken(),0);
        busy();
        if (question!=null) {
            TextView user=label(question,16,PAPER);
            user.setPadding(dp(13),dp(10),dp(13),dp(10));
            user.setBackground(surface(PANEL)); user.setTextIsSelectable(true);
            add(feed,user,18);
            prompt.setText("");
        }
        final int profile=threads;
        final int count=profile==Policy.AUTO ? 6 : profile;
        final boolean useGpu=vulkan, fastCores=preferFast;
        final boolean quick=fast;
        final boolean test=question==null;
        final boolean usePrivate=mode==Mode.CHAT && privateChat;
        final boolean small=mode==Mode.CHAT && compactChat && !useGpu && chatWeights==0;
        final String system=scene ? Conversation.SCENE : instructions;
        final Conversation session=sessions.use(scene);
        final OutputLora.Trial[] trials=!comparison ? null : styles ? OutputLora.styles(slider) : OutputLora.levels(system);
        final String comparisonLabel=styles ? "Libera e Scena · "+OutputLora.label(slider) : "Confronto LoRA IT · "+styleName();
        final boolean skills=mode==Mode.ABILITY;
        final boolean isolated=mode==Mode.ORIGINAL || mode==Mode.INT8 || mode==Mode.HEAD || skills || comparison;
        final int weightsIndex=(!test || skills) ? chatWeights : mode==Mode.HEAD ? 2 : mode==Mode.INT8 ? 1 : 0;
        final int pulseProfile=weightsIndex>=3 ? weightsIndex : 0;
        final boolean q4=weightsIndex==5 || weightsIndex==6;
        final boolean useInt8=weightsIndex==1 || weightsIndex==2, headOnly=weightsIndex==2;
        final boolean wide=pulseProfile!=0 || (wideChat && mode==Mode.CHAT && !useInt8 && !small && !useGpu);
        final int amount=OutputLora.effective(loraEnabled,loraAmount,quick,useGpu,weightsIndex,mode==Mode.CHAT);
        String action=comparison ? comparisonLabel : skills ? "Test capacità" : isolated ? PROFILES[weightsIndex] :
                test ? (mode==Mode.COMPLETE ? "Completo · 3 × 32 + 128" : "Breve · 3 × 32") : (quick ? "Fast" : "Think")+" · "+styleName();
        if (small) action+=" · FP16";
        if (pulseProfile!=0) action+=" · "+PROFILES[pulseProfile];
        if (wide) action+=" · Prompt 8/4/2";
        if (amount>0) action+=" · LoRA "+OutputLora.label(amount);
        add(feed,label(action+"  ·  "+Policy.label(profile),13,LILAC),14);
        TextView output=label("",test ? 14 : 18,PAPER);
        output.setTextIsSelectable(true); add(feed,output,6);
        TextView stats=label("",13,MUTED); stats.setTextIsSelectable(true); add(feed,stats,6);
        bottom(); status.setText("Preparazione…");
        long start=System.nanoTime();
        worker.execute(()->{
            try {
                if (isolated) {
                    engine.close();
                    int level=Device.thermalLevel(this);
                    if (level>=2 || headroom()<768) {
                        progress("Attendi che il telefono sia fresco e che ci sia RAM disponibile.");
                        return;
                    }
                    inProbe=true;
                }
                if (bpe==null) bpe=new Bpe(getAssets().open("vocab.bin"));
                if (usePrivate) verifyPrivate();
                else verify();
                if (stopped) return;
                Conversation.Turn turn=test ? null : session.begin(bpe,question,quick,system);
                int needed=comparison ? OutputLora.capacity(bpe,trials,draft) :
                    test ? (adaptiveCache ? 512 : 1536) :
                    Engine.slots(turn.prompt.length,Conversation.OUTPUT);
                // Grow only between chat turns. A benchmark always uses its
                // selected capacity regardless of the previous conversation.
                boolean warm=enginePrivate==usePrivate && engine.compact()==small && engine.wide()==wide &&
                        engine.pulseProfile()==pulseProfile && engine.fits(count,useGpu,needed) && engine.cached()==useInt8 && engine.headOnly()==headOnly &&
                        (!test || engine.capacity()==needed);
                String local="";
                if (!warm) {
                    progress(useGpu ? "Preparazione Vulkan…" : "Apertura del motore…");
                    try (ParcelFileDescriptor file=usePrivate ?
                            ParcelFileDescriptor.open(ModelCopy.target(getNoBackupFilesDir()),ParcelFileDescriptor.MODE_READ_ONLY) :
                            getContentResolver().openFileDescriptor(model,"r")) {
                        if (file==null || file.getStatSize()<0)
                            throw new IOException("Scegli una copia nella memoria interna.");
                        if (pulseProfile!=0 && !q4) {
                            progress("Preparazione "+PROFILES[pulseProfile]+"…");
                            engine.openPulse(file.getFd(),count,needed,pulseProfile);
                        } else if (wide) engine.openWide(file.getFd(),count,needed);
                        else engine.open(file.getFd(),count,useGpu,needed,false,small);
                        enginePrivate=usePrivate;
                    }
                    if (useInt8 || q4) {
                        if (useInt8) engine.setHeadOnly(headOnly);
                        long packing=System.nanoTime();
                        engine.preferFast(fastCores);
                        inProbe=true;
                        boolean reused=LocalWeights.attach(engine,getNoBackupFilesDir(),expected(),
                                ()->stopped || !foreground,this::progress,q4 ? weightsIndex : 0);
                        inProbe=isolated;
                        local="\nCache "+(q4 ? "Q4" : "INT8")+" · "+(reused ? "riusata" : "creata")+
                                (q4 ? " · 886,5 MiB · " : " · 472,2 MiB · ")+
                                Timing.seconds(System.nanoTime()-packing)+" incl. verifica";
                    }
                }
                if (stopped) return;
                engine.preferFast(fastCores);
                if (amount>0 || (comparison && (!styles || slider>0))) {
                    if (!engine.hasLora()) {
                        progress("Verifica LoRA IT…");
                        engine.installLora(expected(),()->getAssets().open(OutputLora.ASSET));
                    }
                } else engine.releaseLora();
                if (stopped) return;
                String setup=(warm ? "Motore già aperto" : "Preparazione "+Timing.seconds(System.nanoTime()-start));
                setup+=" · Cache "+engine.capacity()+local+(small ? " · Stato FP16 (−130 MiB)" : " · FP32 · 3 banchi attivi su 5, aggiornamento diretto");
                if (pulseProfile!=0) setup+="\n"+PROFILES[pulseProfile]+" · Prompt 8/4/2";
                if (comparison) {
                    int events=interruptions();
                    int selected=profile==Policy.AUTO ? 5 : profile;
                    engine.useThreads(selected);
                    StringBuilder report=new StringBuilder("Shinkei Lab 0.30 · LoRA IT 0.1\nFast · CPU · A originale · "+
                            selected+" thread · "+trials.length+" sessioni indipendenti\n"+comparisonLabel);
                    boolean complete=OutputLora.compare(engine,bpe,trials,draft,
                            ()->stopped || !foreground || interruptions()!=events || Device.thermalLevel(this)>=3,
                            this::progress,s->update(output,s),report);
                    if (!complete) report.append("\n\nConfronto interrotto");
                    showReport(output,stats,report.toString(),"Chat e impostazioni invariate · 96 token per risposta");
                    progress(complete ? "Confronto terminato" : "Confronto incompleto");
                } else if (skills) {
                    int events=interruptions();
                    engine.useThreads(profile);
                    StringBuilder report=new StringBuilder("Shinkei Lab 0.30 · "+Policy.label(profile)+
                            " · "+engine.backend()+" · "+setup);
                    boolean complete=Ability.run(engine,bpe,Conversation.FREE.equals(system),
                            ()->stopped || !foreground || interruptions()!=events || Device.thermalLevel(this)>=3,
                            this::progress,s->update(output,s),report);
                    if (!complete) report.append("\n\nTest interrotto · risultati parziali");
                    showReport(output,stats,report.toString(),"Test Fast indipendenti · Chat invariata");
                    progress(complete ? "Test terminato" : "Test incompleto");
                } else if (test) benchmark(output,stats,setup,profile,mode);
                else generate(session,turn,quick,output,stats,setup+
                        (usePrivate ? " · Copia privata" : " · Documento"),start,profile,amount);
                if (useGpu && engine.backend().startsWith("CPU")) {
                    runOnUiThread(()->{
                        vulkan=false;
                        paint(accelerator,false);
                        accelerator.setText("Vulkan · CPU attiva");
                    });
                }
            } catch (PressureGuard.Pause pause) {
                engine.close();
                String note="Calcolo interrotto · "+pause.getMessage();
                prefs.edit().putString("pressure19",note).apply();
                update(stats,note);
                progress("Motore rilasciato · nessun riavvio automatico");
                if (!test) runOnUiThread(()->prompt.setText(question));
            } catch (Exception e) {
                engine.close(); checked=null; privateChecked=false;
                update(stats,"Errore · "+e.getMessage());
                progress("Operazione non riuscita");
                if (!test) runOnUiThread(()->prompt.setText(question));
            } finally {
                inProbe=false;
                if (isolated) engine.close();
                finishWork();
            }
        });
    }

    private void generate(Conversation session,Conversation.Turn turn,boolean quick,TextView output,TextView stats,String setup,long start,int profile,int amount) {
        int limit=Conversation.OUTPUT;
        RunStats run=new RunStats(engine,adaptive,profile,()->Device.thermalLevel(this));
        run.monitor(this::headroom,this::interruptions,false,true);
        Timing timing=new Timing();
        long[] firstText={0};
        int reused=engine.fastChat(turn.prompt,limit,true,amount,(id,step)->{
            if (stopped) return false;
            if (id<0) progress("Lettura · "+step+" / "+turn.prompt.length+" · "+run.active());
            else {
                timing.token();
                if (turn.accept(id)) {
                    String value=turn.answer();
                    if (!value.isEmpty() && !value.endsWith("\uFFFD")) {
                        if (firstText[0]==0) firstText[0]=System.nanoTime();
                        update(output,value);
                    }
                }
                progress((turn.answering ? "Risposta" : "Elaborazione")+" · "+turn.count+" / "+limit+" · "+timing.rate()+" · "+run.active());
            }
            run.step(id,step);
            return !stopped;
        });
        String total=Timing.seconds(System.nanoTime()-start);
        String metrics=timing.summary()+" · "+reused+" token riusati"
            +"\nPrima parola "+(firstText[0]==0 ? "—" : Timing.seconds(firstText[0]-start))
            +" · Totale "+total;
        String answer=turn.answer();
        boolean complete=!stopped && !answer.isEmpty() && turn.count<limit;
        if (complete) session.commit(turn);
        String note=stopped ? "Interrotto" : turn.count==limit ? "Limite di "+limit+" token raggiunto" :
                    answer.isEmpty() ? "Nessuna risposta finale" : "Completato";
        if (!complete) note+=" · Turno escluso dalla memoria";
        else if (turn.removed>0) note+=" · Esclusi "+turn.removed+" turni precedenti";
        String report=note+"\n"+metrics+"\n"+setup+"\nLoRA IT · "+OutputLora.label(amount)+"\n"+run.finish()+"\n"+sample()+"\n"+Device.clocks();
        String brief=turn.count+" token · "+timing.rate()+" · "+total
            +"\nPrima parola "+(firstText[0]==0 ? "—" : Timing.seconds(firstText[0]-start))
            +" · "+run.active()+" · Dettagli  ›";
        update(stats,brief);
        runOnUiThread(()->{
            stats.setTextIsSelectable(false);
            stats.setTextColor(LILAC);
            stats.setOnClickListener(v->new AlertDialog.Builder(this).setTitle("Dettagli della risposta")
                .setMessage(report).setNegativeButton("Chiudi",null)
                .setPositiveButton("Copia",(d,w)->getSystemService(ClipboardManager.class)
                    .setPrimaryClip(ClipData.newPlainText("Shinkei Lab 0.30",report))).show());
        });
        progress(note);
    }

    private void benchmark(TextView output,TextView stats,String setup,int threads,Mode mode) {
        final boolean isolated=mode==Mode.ORIGINAL || mode==Mode.INT8 || mode==Mode.HEAD;
        final boolean extended=mode==Mode.COMPLETE || isolated;
        String variant=PROFILES[mode==Mode.HEAD ? 2 : mode==Mode.INT8 ? 1 : 0];
        if (isolated) setup=variant+" · "+setup;
        final boolean adaptiveCache=mode!=Mode.LEGACY;
        // Fixed prompt, reset each trial, no chat mutation or text rendering.
        int[] ids=bpe.prompt("quanto fa 4+4",false);
        int startPauses=pauses,startWarnings=memoryWarnings;
        Policy benchmarkPolicy=new Policy();
        StringBuilder report=new StringBuilder("Shinkei Lab 0.30 · "+Policy.label(threads)+" · "+setup+"\n"+sample());
        update(output,report.toString());
        progress("Riscaldamento automatico…");
        RunStats warmup=new RunStats(engine,new Policy(),threads,()->Device.thermalLevel(this));
        long begin=System.nanoTime();
        engine.warmUp(ids,(id,step)->!stopped);
        if (stopped) return;
        report.append("\n\nRiscaldamento escluso · ").append(Timing.seconds(System.nanoTime()-begin))
              .append("\n").append(warmup.finish()).append("\n").append(sample());
        update(output,report.toString());
        int[] reference=new int[32];
        boolean readyForLong=true;
        boolean repeatable=true;
        String shortSummary="";
        int initialThermal=Device.thermalLevel(this);
        int[][] samples=new int[3][32];
        {
            Timing[] times=new Timing[3];
            for (int i=1;i<=3 && !stopped;i++) {
                if (isolated && (pauses!=startPauses || memoryWarnings!=startWarnings ||
                        !foreground || headroom()<768 || Device.thermalLevel(this)>=3)) {
                    report.append("\nSerie interrotta · temperatura, memoria o pausa");
                    readyForLong=false;
                    break;
                }
                final int trial=i;
                RunStats run=new RunStats(engine,benchmarkPolicy,threads,()->Device.thermalLevel(this));
                run.monitor(this::headroom,this::interruptions,true,adaptiveCache);
                Timing timing=times[i-1]=new Timing();
                engine.trial(ids,!extended && trial==3,(id,step)->{
                    if (stopped || (isolated && (!foreground || pauses!=startPauses ||
                            memoryWarnings!=startWarnings || (id>=0 && timing.count%8==0 &&
                            Device.thermalLevel(this)>=3)))) return false;
                    if (id>=0) {
                        samples[trial-1][timing.count]=id;
                        if (trial==3) reference[timing.count]=id;
                        timing.token();
                    }
                    run.step(id,step);
                    progress("Prova "+trial+" / 3 · "+run.active()+" · "+(id<0 ? "lettura" : timing.count+" / 32 · "+timing.rate()));
                    return !stopped;
                });
                if (stopped) break;
                report.append("\n\nProva ").append(i).append("  ·  ").append(timing.summary())
                      .append("\n").append(run.finish()).append("\n").append(sample())
                      .append("\n").append(Device.clocks());
                update(output,report.toString());
                if (timing.count!=32) {
                    report.append("\nProva parziale · esclusa dal confronto");
                    readyForLong=false;
                    break;
                }
            }
            if (stopped) return;
            if (readyForLong) {
                shortSummary=Timing.medians(times[0],times[1],times[2]);
                report.append("\n\n").append(shortSummary);
                repeatable=java.util.Arrays.equals(samples[0],samples[1]) &&
                           java.util.Arrays.equals(samples[1],samples[2]);
                if (isolated) report.append(repeatable ? "\nTre sequenze identiche" : "\nSequenze diverse");
            }
            update(output,report.toString());
        }
        boolean interrupted=pauses!=startPauses || memoryWarnings!=startWarnings;
        boolean longRun=extended && readyForLong && !stopped && !interrupted && foreground && Device.thermalLevel(this)<3;
        if (longRun) {
            // Keep the selected profile for the entire endurance run.
            // This independent sequence stays outside all short-trial statistics.
            RunStats run=new RunStats(engine,benchmarkPolicy,threads,()->Device.thermalLevel(this));
            run.monitor(this::headroom,this::interruptions,128,true);
            Timing timing=new Timing();
            int[] same={0};
            int[] generated=new int[128];
            engine.trial(ids,128,!isolated,(id,step)->{
                if (stopped) return false;
                if (id>=0) {
                    generated[timing.count]=id;
                    if (timing.count<32 && reference[timing.count]==id) same[0]++;
                    timing.token();
                }
                run.step(id,step);
                if (id>=0 && timing.count%8==0 &&
                        (Device.thermalLevel(this)>=3 || !foreground || memoryWarnings!=startWarnings))
                    return false;
                progress("Durata · "+run.active()+" · "+(id<0 ? "lettura" : timing.count+" / 128 · "+timing.rate()));
                return !stopped;
            });
            String duration=timing.summary();
            String details=run.finish();
            report.append("\n\nDurata · ").append(duration).append("\n").append(details);
            if (timing.count>=32) report.append("\nToken uguali alla prova 3 · ").append(same[0]).append("/32");
            if (timing.count<128) report.append("\nProva parziale · interruzione o fine risposta");
            report.append("\n").append(sample()).append("\n").append(Device.clocks());
            longRun=timing.count==128;
            if (isolated && longRun && !stopped && foreground && Device.thermalLevel(this)<3 &&
                    pauses==startPauses && memoryWarnings==startWarnings) {
                String key="lab026-"+threads+"-"+preferFast+"-";
                String other=mode==Mode.ORIGINAL ? "C" : "A";
                String history=TrialDigest.prefixes(generated);
                String fingerprint=TrialDigest.full(history);
                String mine=key+variant.charAt(0);
                String peer=key+other;
                long now=System.currentTimeMillis();
                long then=prefs.getLong(peer+"-at",0);
                String last=TrialDigest.recent(then,now) ? prefs.getString(peer,null) : null;
                report.append("\nImpronta dei 128 token · ").append(fingerprint.substring(0,16));
                if (!repeatable || same[0]!=32) {
                    report.append("\nRiferimento instabile · confronto escluso");
                    prefs.edit().remove(mine).remove(mine+"-at").remove(mine+"-summary").apply();
                } else {
                    int prefix=TrialDigest.common(history,last);
                    if (prefix>=0) report.append("\nRispetto all’ultima prova ").append(other)
                        .append(prefix==128 ? " · 128 token identici" :
                            " · prima scelta diversa a T"+(prefix+1)+" · prefisso "+prefix+"/128");
                    String saved=variant+" · term. "+initialThermal+" → "+Device.thermalLevel(this)+
                        "\n"+shortSummary+"\nDurata · "+duration+"\n"+details;
                    String previous=prefs.getString(peer+"-summary",null);
                    if (prefix>=0 && previous!=null) {
                        report.append("\n\nConfronto · prova precedente di ").append((now-then)/60000)
                            .append(" min fa\n").append(previous);
                        if (prefix<128) report.append("\nDopo la prima differenza gli ingressi possono cambiare.");
                    } else report.append("\nA telefono fresco esegui ").append(other)
                        .append(" con le stesse impostazioni entro 24 ore.");
                    prefs.edit().putString(mine,history).putLong(mine+"-at",now)
                        .putString(mine+"-summary",saved).apply();
                }
            }
            update(output,report.toString());
        } else if (extended && readyForLong) {
            report.append("\n\nProva lunga sospesa · pausa, memoria o temperatura");
        }
        if (!isolated && readyForLong && !stopped && (!extended || longRun)) {
            inProbe=true;
            try {
                int level=Device.thermalLevel(this);
                int free=headroom();
                boolean full=mode==Mode.COMPLETE && SpikeReport.allowFull(level,free,
                        pauses!=startPauses || memoryWarnings!=startWarnings,vulkan);
                if (mode==Mode.COMPLETE && !full) report.append("\n\nINT8 completo escluso · term. ").append(level)
                    .append(" · margine ").append(free).append(" MiB · Vulkan ").append(vulkan ? "sì" : "no");
                if (!foreground || stopped || level>=3 || memoryWarnings!=startWarnings)
                    report.append("\n\nTest impulsi sospeso");
                else {
                    progress(full ? "Confronto su 151.936 righe…" : "Confronto impulsi…");
                    report.append("\n\n").append(SpikeReport.format(engine.spikes(full)));
                }
            } catch (RuntimeException e) {
                report.append("\nTest sperimentale interrotto · ").append(e.getMessage());
            } finally { inProbe=false; }
        }
        report.append("\n\nPause app ").append(pauses-startPauses)
              .append(" · Avvisi memoria ").append(memoryWarnings-startWarnings);
        showReport(output,stats,report.toString(),"T indica il token. I fault riguardano tutta l’app. Per la pausa massima separo i 36 livelli, l’uscita e il tempo restante. P95 è il 95° percentile degli intervalli.");
        if (!stopped) progress(readyForLong && (!extended || longRun) ? "Benchmark terminato · Chat invariata" : "Benchmark incompleto");
    }

    private void showReport(TextView output,TextView stats,String result,String note) {
        showReport(output,stats,result,note,null);
    }

    private void showReport(TextView output,TextView stats,String result,String note,String summary) {
        update(output,summary==null ? result : summary);
        update(stats,note);
        runOnUiThread(()->{
            if (summary!=null) {
                Button details=button("Dettagli del test");
                details.setOnClickListener(v->{
                    boolean expand=!details.isSelected();
                    details.setSelected(expand);
                    details.setText(expand ? "Mostra riepilogo" : "Dettagli del test");
                    output.setText(expand ? result : summary);
                    scroll.post(()->scroll.scrollTo(0,output.getTop()));
                });
                add(feed,details,6);
            }
            Button copy=button("Copia risultati");
            copy.setOnClickListener(v->{
                getSystemService(ClipboardManager.class).setPrimaryClip(
                    ClipData.newPlainText("Shinkei Lab 0.30 · Risultati",result));
                copy.setText("Risultati copiati");
            });
            add(feed,copy,6);
            bottom();
        });
    }

    @Override public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        if (level>=TRIM_MEMORY_RUNNING_LOW) {
            if (level!=TRIM_MEMORY_UI_HIDDEN) {
                memoryWarnings++;
                stopProbe("Avviso memoria di Android");
            }
            if (inProbe) engine.stop();
            if (!running) worker.execute(engine::close);
        }
    }
    @Override protected void onDestroy() {
        stopped=true; engine.stop();
        stopProbe("Schermata chiusa");
        worker.execute(engine::close);
        super.onDestroy();
    }
}
