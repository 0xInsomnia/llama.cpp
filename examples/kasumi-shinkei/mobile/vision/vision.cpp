#include "llama.h"
#include "ggml-cpu.h"
#include "mtmd-helper.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <sys/resource.h>
static void check(bool ok,const char * s) { if (!ok) throw std::runtime_error(s); }
#define SHINKEI_FUSED
#define SHINKEI_QWEN35
#define SHINKEI_SELECTIVE
#include "../tests/qwen/prompt-events.h"

using namespace std;
using Clock=chrono::steady_clock;
static double seconds(Clock::time_point t) { return chrono::duration<double>(Clock::now()-t).count(); }
static long faults() { rusage r{}; return getrusage(RUSAGE_SELF,&r)==0?r.ru_majflt:-1; }
static atomic<bool> interrupted{false};
static bool aborting(void *) {return interrupted.load();}
static bool loading(float,void *) {return !aborting(nullptr);}
static void active(){check(!aborting(nullptr),"Interrotto");}
template<class T,void (*F)(T*)> using owned=unique_ptr<T,decltype(F)>;
static string clean(string s) {
    for (string tag:{"<|","<think","</think",mtmd_default_marker()}) {
        for(size_t p=0;(p=s.find(tag,p))!=string::npos;p++) s[p]=' ';
    }
    return s;
}
#include "dialogue.h"
#include "lexical.h"
// Single worker. Keep the sequence only if the next text prompt contains
// exactly the decoded IDs. Hybrid recurrent memory cannot be rewound.
struct Session {
    owned<llama_model,llama_model_free> model{nullptr,llama_model_free};
    owned<llama_context,llama_free> context{nullptr,llama_free};
    vector<llama_token> ids;
    string path;
    size_t pairs=0;
    int threads=0;
    float threshold=-1;
    void clear(){
        context.reset();
        model.reset();
        ids.clear();
        pairs=0;
        path.clear();
    }
    void discard_sequence(){context.reset();ids.clear();pairs=0;}
};
struct Replay {
    vector<llama_token> feed,choices;
    int steps=0;
    long decode_faults=-1;
};
struct Response {
    string answer;
    int reused=0, scans=0;
    int64_t vocab_skipped=0;
    int kept=0, turns=0, tokens=0, input=0, layers=0, steps=0;
    long major=0;
    int64_t skipped=0;
    double first=0, elapsed=0;
    bool cap=false;
    string summary() const {
        char buf[400];
        snprintf(buf,sizeof(buf),"%d in (%d riusati) · %d out%s · primo %.2f s · %.2f tok/s\nMemoria %d/%d · fault %ld · impulsi %d/31 · righe up −%.2f%%\nVocabolario selettivo %d/%d passi · righe saltate %.2f%%",
            input,reused,tokens,cap?" (limite)":"",first,steps && elapsed>0 ? steps/elapsed : 0.,kept,turns,major,layers,
            steps?100.*skipped/(steps*32.*pulse::rows):0.,scans,steps,
            steps?100.*vocab_skipped/(steps*double(lexical::size)):0.);
        return buf;
    }
};
static Response answer(const char * model,const char * projector,const string & question,
        const string & prev,const string & last,const unsigned char * rgb,int width,int height,
        float threshold,int limit,int threads,function<void(const string &)> emit,Session * cache=nullptr,Replay * replay=nullptr,bool vocab_events=false,const string & system="") {
    auto begin=Clock::now();
    auto major=faults();
    active();
    check(!question.empty() && question.size()<=12000,"Domanda vuota o troppo lunga");
    check(limit>0 && limit<=1024,"Limite errato");
    pulse::reset();
    pulse::mode=threshold<0?pulse::dense:pulse::skip;
    pulse::min_fraction=threshold;
    pulse::generating=pulse::fitting=false;
    Session local;
    Session & run=cache?*cache:local;
    // A failed call must not leave a partially advanced sequence.
    struct Rollback {
        Session & session;
        bool success=false;
        ~Rollback(){if(!success) session.clear();}
    } rollback{run};
    if(run.path!=model)run.clear();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0; mp.progress_callback=loading;
    auto & m=run.model;
    if(!m){
        m.reset(llama_model_load_from_file(model,mp));
        run.path=model;
    }
    active();
    check(bool(m),"Apertura Qwen fallita");
    char arch[64]={};
    llama_model_meta_val_str(m.get(),"general.architecture",arch,sizeof arch);
    check(string(arch)=="qwen35" && llama_model_n_layer(m.get())==32 && llama_model_n_embd(m.get())==2560,
        "Serve il modello Qwen3.5 4B indicato");
    auto v=llama_model_get_vocab(m.get());
    auto cp=llama_context_default_params();
    cp.n_ctx=2048; cp.n_batch=cp.n_ubatch=256;
    cp.n_threads=cp.n_threads_batch=threads; cp.offload_kqv=cp.op_offload=false;
    cp.abort_callback=aborting;
    auto & c=run.context;
    if(rgb || replay || run.threshold!=threshold || run.threads!=threads)run.discard_sequence();
    Dialogue dialog(question,prev,last,rgb!=nullptr,system);
    vector<llama_token> ids(cp.n_ctx);
    auto count=[&](const string & text) {
        return llama_tokenize(v,text.c_str(),text.size(),ids.data(),ids.size(),false,true);
    };
    if(!system.empty()){
        int instructions=count(dialog.intro);
        check(instructions>0 && instructions<=768,
            "Istruzioni oltre 768 token. Accorcia il prompt o le note della scena.");
    }
    auto matches=[&](int n){
        return c && !run.ids.empty() && n>=int(run.ids.size())+8 &&
               equal(run.ids.begin(),run.ids.end(),ids.begin());
    };
    Response out;
    out.turns=int(dialog.turns.size());
    int text_size=0;
    if(!rgb && c && !run.ids.empty())
        text_size=dialog.extend(run.pairs,cp.n_ctx,limit,count,matches);
    if(!text_size)dialog.fit(cp.n_ctx,limit,count);
    if(!rgb){
        if(!text_size)text_size=count(dialog.prompt());
        check(text_size>0,"Il messaggio è troppo lungo. Accorcialo e riprova.");
        if(matches(text_size))out.reused=int(run.ids.size());
        else run.discard_sequence();
    }
    if(!c) c.reset(llama_init_from_model(m.get(),cp));
    check(bool(c),"Memoria insufficiente per il contesto");
    run.threads=threads;
    run.threshold=threshold;
    lexical::begin(v,vocab_events && !rgb,dialog.prompt());
    llama_pos pos=out.reused;
    owned<llama_batch_ext,llama_batch_ext_free> b(llama_batch_ext_init(c.get()),llama_batch_ext_free);
    auto process=[&](const llama_token * ids,int n,bool logits){
        llama_batch_ext_clear(b.get());
        for(int i=0;i<n;++i) {
            int k=llama_batch_ext_add_token(b.get(),0,ids[i]);
            check(k>=0 && llama_batch_ext_set_pos(b.get(),k,&pos),"Posizione non valida");
            if(logits && i==n-1) check(llama_batch_ext_set_output_logits(b.get(),k,true),"Output non valido");
            ++pos;
        }
        active();
        if(pulse::generating)pulse::prepare_step();
        int rc=llama_process(c.get(),LLAMA_PROCESS_TYPE_DECODE,b.get());
        active();
        check(!rc,"Decodifica fallita");
    };
    auto budget=[&](size_t n) {
        limit=allowance(cp.n_ctx,int(n),limit);
        out.kept=int(dialog.used);
        out.input=int(n);
    };
    if(rgb) {
        check(width>0 && height>0 && width<=1024 && height<=1024,"Dimensioni immagine non valide");
        auto vp=mtmd_context_params_default();
        vp.use_gpu=false; vp.n_threads=threads; vp.warmup=false;
        vp.image_min_tokens=196; vp.image_max_tokens=256;
        vp.progress_callback=loading;
        owned<mtmd_context,mtmd_free> vision(mtmd_init_from_file(projector,m.get(),vp),mtmd_free);
        active();
        check(vision && mtmd_support_vision(vision.get()),"Componente visivo non disponibile");
        owned<mtmd_bitmap,mtmd_bitmap_free> bmp(mtmd_bitmap_init(width,height,rgb),mtmd_bitmap_free);
        owned<mtmd_input_chunks,mtmd_input_chunks_free> chunks(mtmd_input_chunks_init(),mtmd_input_chunks_free);
        const mtmd_bitmap * pic=bmp.get();
        for (;;) {
            string prompt=dialog.prompt();
            mtmd_input_text text{prompt.c_str(),prompt.size(),false,true};
            check(pic && chunks && !mtmd_tokenize(vision.get(),chunks.get(),&text,&pic,1),"Immagine non leggibile");
            size_t tokens=mtmd_helper_get_n_tokens(chunks.get());
            if(!dialog.used || tokens+limit<=cp.n_ctx){budget(tokens);break;}
            --dialog.used;
            chunks.reset(mtmd_input_chunks_init());
            active();
        }
        size_t n=mtmd_input_chunks_size(chunks.get());
        int images=0;
        for(size_t i=0;i<n;i++) {
            auto part=mtmd_input_chunks_get(chunks.get(),i);
            bool tail=i+1==n;
            images+=mtmd_input_chunk_get_type(part)==MTMD_INPUT_CHUNK_TYPE_IMAGE;
            if(tail) check(images==1 && mtmd_input_chunk_get_type(part)==MTMD_INPUT_CHUNK_TYPE_TEXT,"Sequenza visiva incompleta");
            pulse::fitting=tail;
            active();
            int rc=mtmd_helper_eval_chunk_single(vision.get(),c.get(),part,pos,0,cp.n_batch,tail,&pos);
            active();
            check(!rc,"Analisi immagine interrotta");
        }
        check(images==1,"Manca immagine");
        llama_synchronize(c.get());
        // Free the projector, image buffers and scratch before generation.
    } else {
        int n=text_size;
        budget(n);
        run.ids.assign(ids.begin(),ids.begin()+n);
        for(int i=out.reused;i<n;){
            int take=min(n-i,256);
            if(n-i>256 && n-i<280) take-=24;
            pulse::fitting=(i+take==n);
            process(ids.data()+i,take,pulse::fitting);
            i+=take;
        }
    }
    pulse::fitting=false; pulse::generating=true;
    for(auto & s:pulse::stages) out.layers+=s.fitted;
    auto start=Clock::now();
    long initial_faults=faults();
    if(replay) {
        check(replay->steps>0 && replay->steps<limit &&
            (replay->feed.empty() || int(replay->feed.size())==replay->steps),"Sequenza non valida");
        replay->choices.clear();
        replay->choices.reserve(replay->steps+1);
    }
    for(int k=0;k<limit;k++){
        active();
        auto logits=llama_get_logits_ith(c.get(),-1);
        check(logits,"Risposta vuota");
        llama_token id=max_element(logits,logits+llama_vocab_n_tokens(v))-logits;
        check(isfinite(logits[id]),"Valori non validi");
        lexical::observe(logits,id,k);
        if(!k) {start=Clock::now();out.first=seconds(begin);}
        if(replay) {
            replay->choices.push_back(id);
            if(k==replay->steps)break;
            if(!replay->feed.empty())id=replay->feed[k];
            check(!llama_vocab_is_eog(v,id),"Risposta di riferimento troppo breve");
        } else if(llama_vocab_is_eog(v,id)) break;
        char buf[2048];
        int n=llama_token_to_piece(v,id,buf,sizeof buf,0,false);
        check(n>=0 && n<=int(sizeof buf),"Token non valido");
        out.answer.append(buf,n);
        ++out.tokens;
        emit(out.answer);
        if(k+1==limit){out.cap=true;break;}
        process(&id,1,true);
        if(!rgb && !replay)run.ids.push_back(id);
        ++out.steps;
    }
    check(out.answer.find_first_not_of(" \t\n\r")!=string::npos,
          "EMPTY_GENERATION");
    out.elapsed=seconds(start); out.major=faults()-major;
    for(auto & s:pulse::stages) if(s.fitted) check(s.calls==out.steps,"Conteggio impulsi incoerente");
    out.skipped=pulse::avoided();
    out.scans=lexical::partial;
    out.vocab_skipped=lexical::omitted;
    check(!lexical::ticks || lexical::ticks==out.steps,"Conteggio vocabolario incoerente");
    if(replay)replay->decode_faults=faults()-initial_faults;
    check(rgb || replay || size_t(pos)==run.ids.size(),"Posizione incoerente");
    b.reset();
    if(rgb || replay || out.cap)run.discard_sequence();
    else run.pairs=dialog.used+1;
    rollback.success=true;
    return out;
}
#if defined(SHINKEI_COMPARE_MODELS)
#include "compare-models.h"
#elif defined(SHINKEI_STARTUP)
#include "startup.h"
#elif defined(SHINKEI_VOCAB_TEST)
#include "test-vocab.h"
#elif defined(SHINKEI_SWEEP)
#include "sweep.h"
#elif defined(SHINKEI_SERIES)
#include "series.h"
#elif !defined(__ANDROID__) && !defined(SHINKEI_JNI_TEST)
int main(int argc,char **argv) try {
    check(argc==6,"model projector threshold limit threads");
    llama_backend_init();
    string line;
    while(getline(cin,line)){
        auto sep=line.find('\t');
        check(sep!=string::npos,"expected ppm or dash + tab + question");
        auto file=line.substr(0,sep);
        vector<unsigned char> data;
        int w=0,h=0;
        if(file!="-") {
            ifstream f(file,ios::binary);
            string magic;int depth;
            f>>magic>>w>>h>>depth;f.get();
            check(f && magic=="P6" && depth==255 && w>0 && h>0 && w<=1024 && h<=1024,"bad ppm");
            data.resize(w*h*3);check(bool(f.read((char*)data.data(),data.size())),"short image");
        }
        auto r=answer(argv[1],argv[2],line.substr(sep+1),"","",data.empty()?nullptr:data.data(),w,h,stof(argv[3]),stoi(argv[4]),stoi(argv[5]),[](auto &){});
        for(char & x:r.answer) if(x=='\t'||x=='\r'||x=='\n') x=' ';
        cout<<file<<'\t'<<r.answer<<'\t'<<r.tokens<<'\t'<<r.cap<<'\t'<<r.layers<<'\t'<<r.skipped<<'\t'<<r.steps<<'\t'<<r.first<<'\t'<<r.elapsed<<'\t'<<r.major<<endl;
    }
} catch(const exception & e) {cerr<<e.what()<<endl;return 1;}
#else
#include "bridge.h"
#endif
