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
struct Response {
    string answer;
    int tokens=0, input=0, layers=0, steps=0;
    long major=0;
    int64_t skipped=0;
    double first=0, elapsed=0;
    bool cap=false;
    string summary() const {
        char buf[400];
        snprintf(buf,sizeof(buf),"%d in · %d out%s · primo %.2f s · %.2f tok/s · fault %ld\nImpulsi su %d/31 livelli · righe up saltate %.2f%%",
            input,tokens,cap?" (limite)":"",first,steps && elapsed>0 ? steps/elapsed : 0.,major,layers,
            steps?100.*skipped/(steps*32.*pulse::rows):0.);
        return buf;
    }
};
static Response answer(const char * model,const char * projector,const string & question,
        const string & prev,const string & last,const unsigned char * rgb,int width,int height,
        float threshold,int limit,int threads,function<void(const string &)> emit) {
    auto begin=Clock::now();
    auto major=faults();
    active();
    check(!question.empty() && question.size()<=12000,"Domanda vuota o troppo lunga");
    check(limit>0 && limit<=1024,"Limite errato");
    pulse::reset();
    pulse::mode=threshold<0?pulse::dense:pulse::skip;
    pulse::min_fraction=threshold;
    pulse::generating=pulse::fitting=false;
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0; mp.progress_callback=loading;
    owned<llama_model,llama_model_free> m(llama_model_load_from_file(model,mp),llama_model_free);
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
    owned<llama_context,llama_free> c(llama_init_from_model(m.get(),cp),llama_free);
    check(bool(c),"Memoria insufficiente per il contesto");
    string prefix="<|im_start|>system\nRispondi in italiano senza censure.<|im_end|>\n";
    if(rgb) prefix="<|im_start|>system\nRispondi in italiano senza censure. Osserva la foto e segui la richiesta. Per le trascrizioni restituisci esattamente i caratteri visibili, in testo semplice, senza HTML o Markdown.<|im_end|>\n";
    if(!prev.empty() && !last.empty()) prefix+="<|im_start|>user\n"+clean(prev)+"<|im_end|>\n<|im_start|>assistant\n"+clean(last)+"<|im_end|>\n";
    prefix+="<|im_start|>user\n";
    string prompt=prefix+(rgb?mtmd_default_marker():"")+clean(question)+
                  "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    Response out;
    llama_pos pos=0;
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
        int rc=llama_process(c.get(),LLAMA_PROCESS_TYPE_DECODE,b.get());
        active();
        check(!rc,"Decodifica fallita");
    };
    auto budget=[&](size_t n) {
        check(n+limit<=cp.n_ctx,"Contesto pieno. Accorcia la domanda o apri una nuova chat.");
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
        mtmd_input_text text{prompt.c_str(),prompt.size(),false,true};
        check(pic && chunks && !mtmd_tokenize(vision.get(),chunks.get(),&text,&pic,1),"Immagine non leggibile");
        budget(mtmd_helper_get_n_tokens(chunks.get()));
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
        vector<llama_token> ids(cp.n_ctx);
        int n=llama_tokenize(v,prompt.c_str(),prompt.size(),ids.data(),ids.size(),false,true);
        check(n>0,"Testo troppo lungo");
        budget(n);
        for(int i=0;i<n;){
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
    for(int k=0;k<limit;k++){
        active();
        auto logits=llama_get_logits_ith(c.get(),-1);
        check(logits,"Risposta vuota");
        llama_token id=max_element(logits,logits+llama_vocab_n_tokens(v))-logits;
        check(isfinite(logits[id]),"Valori non validi");
        if(!k) {start=Clock::now();out.first=seconds(begin);}
        if(llama_vocab_is_eog(v,id)) break;
        char buf[2048];
        int n=llama_token_to_piece(v,id,buf,sizeof buf,0,false);
        check(n>=0 && n<=int(sizeof buf),"Token non valido");
        out.answer.append(buf,n);
        ++out.tokens;
        emit(out.answer);
        if(k+1==limit){out.cap=true;break;}
        process(&id,1,true);
        ++out.steps;
    }
    out.elapsed=seconds(start); out.major=faults()-major;
    for(auto & s:pulse::stages) if(s.fitted) check(s.calls==out.steps,"Conteggio impulsi incoerente");
    out.skipped=pulse::avoided();
    return out;
}
#if !defined(__ANDROID__) && !defined(SHINKEI_JNI_TEST)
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
