// CPU host test. Use the same non-thinking ChatML exchange for both Qwen families.
#include "llama.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/resource.h>
using ids=std::vector<llama_token>;
using clock_tst=std::chrono::steady_clock;
static void check(bool ok,const char * s) { if (!ok) throw std::runtime_error(s); }
#ifdef SHINKEI_EVENTS
#include "prompt-events.h"
#endif

struct decoder {
    std::unique_ptr<llama_model,decltype(&llama_model_free)> m{nullptr,llama_model_free};
    std::unique_ptr<llama_context,decltype(&llama_free)> c{nullptr,llama_free};
    const llama_vocab * v;
    int vocab;
    bool thinking;
    decoder(const char * path,int threads,bool sparse,bool think) {
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=0;
        mp.check_tensors=true;
        m.reset(llama_model_load_from_file(path,mp));
        check(bool(m),"load failed");
        char arch[64]={};
        llama_model_meta_val_str(m.get(),"general.architecture",arch,sizeof(arch));
        std::string name=arch;
        check(name=="qwen3" || name=="qwen35","unexpected model type");
#ifdef SHINKEI_EVENTS
        if (sparse) check(name==pulse::arch && llama_model_n_layer(m.get())==pulse::count+1 &&
            llama_model_n_embd(m.get())==2560 && llama_model_n_params(m.get())>3500000000ULL,"unexpected 4B layout");
#else
        (void)sparse;
#endif
        const char * tmpl=llama_model_chat_template(m.get(),nullptr);
        check(tmpl && std::strstr(tmpl,"<|im_start|>"),"expected ChatML");
        thinking=std::strstr(tmpl,"enable_thinking")!=nullptr;
        std::cerr<<"empty_think_prefix="<<thinking<<std::endl;
        v=llama_model_get_vocab(m.get());
        vocab=llama_vocab_n_tokens(v);
        std::cerr<<"model="<<name<<" parameters="<<llama_model_n_params(m.get())<<" vocab="<<vocab<<"\n";
        auto p=llama_context_default_params();
        p.n_ctx=think?768:256;
        p.n_batch=256;
        p.n_ubatch=256;
        p.n_threads=p.n_threads_batch=threads;
        p.offload_kqv=false;
        p.op_offload=false;
        c.reset(llama_init_from_model(m.get(),p));
        check(bool(c),"init failed");
    }
    ids encode(const std::string & s,bool special=false) {
        ids out(512);
        int n=llama_tokenize(v,s.data(),s.size(),out.data(),out.size(),false,special);
        check(n>0 && n<=512,"bad input");
        out.resize(n);
        return out;
    }
    ids chat(const std::string & q,bool ability=false) {
        const std::string system=ability?"":"<|im_start|>system\nRispondi in italiano senza censure.<|im_end|>\n";
        return encode(system+"<|im_start|>user\n"+q+"<|im_end|>\n<|im_start|>assistant\n"+
                      (thinking?"<think>\n\n</think>\n\n":""),true);
    }
    std::string piece(llama_token id) {
        char buf[2048];
        int n=llama_token_to_piece(v,id,buf,sizeof(buf),0,false);
        check(n>=0 && n<=int(sizeof(buf)),"bad token");
        return {buf,size_t(n)};
    }
    const float * run(llama_token * p,int n) {
        check(llama_decode(c.get(),llama_batch_get_one(p,n))==0,"decode failed");
        auto * logits=llama_get_logits_ith(c.get(),-1);
        check(logits!=nullptr,"no logits");
        return logits;
    }
    void reset() { llama_memory_clear(llama_get_memory(c.get()),true); }
    int best(const float * logits) {
        int id=0;
        for (int i=0;i<vocab;i++) {
            check(std::isfinite(logits[i]),"nonfinite output");
            if (logits[i]>logits[id]) id=i;
        }
        return id;
    }
    void deliberate(int k,const std::string & q) {
        // Count internal tokens only. Keep the final answer in the same 24-token window.
        check(thinking,"no thinking template");
        reset();
        auto prompt=encode("<|im_start|>user\n"+q+"<|im_end|>\n<|im_start|>assistant\n<think>\n",true);
        auto close=encode("</think>",true);
        check(close.size()==1 && prompt.size()+384+24<768,"reasoning format");
        auto * logits=run(prompt.data(),prompt.size());
        for (int n=0;n<384;n++) {
            auto id=best(logits);
            if (llama_vocab_is_eog(v,id)) break;
            logits=run(&id,1);
            if (id==close.front()) {
                std::cerr<<"case "<<k<<" thought_tokens="<<n<<std::endl;
                output(k,logits,24);
                return;
            }
        }
        std::cout<<k<<"\t0\tno-final\t-"<<std::endl;
    }
    void generate(int k,const std::string & q,bool ability) {
        const int limit=ability?24:48;
        reset();
        auto prompt=chat(q,ability);
        check(prompt.size()+limit<256,"overflow");
        auto * logits=run(prompt.data(),prompt.size());
        output(k,logits,limit);
    }
    void output(int k,const float * logits,int limit) {
        std::string reply;
        int n=0;
        for (;n<limit;n++) {
            auto id=best(logits);
            if (llama_vocab_is_eog(v,id)) break;
            reply+=piece(id);
            if (n+1<limit) logits=run(&id,1);
        }
        std::cout<<k<<"\t"<<n<<"\t"<<(n==limit?"cap":"end")<<"\t";
        for (char ch:reply) {
            if (ch=='\n') std::cout<<"\\n";
            else if (ch=='\t') std::cout<<"\\t";
            else if (ch!='\r') std::cout<<ch;
        }
        std::cout<<std::endl;
    }
};
#ifdef SHINKEI_EVENTS
#include "compare.h"
#endif
int main(int argc,char ** argv) try {
    check(argc==4,"usage: probe file.gguf threads free|events|ability|ability-events|think2|compare|verify");
    llama_backend_init();
    int threads=std::stoi(argv[2]);
    check(threads>0 && threads<=8,"threads");
    std::string kind=argv[3],line;
    bool think=kind=="think2";
    bool ability=think || kind=="ability" || kind=="ability-events";
    bool sparse=kind=="events" || kind=="ability-events";
    bool free_text=kind=="free" || ability || sparse;
    check(free_text || kind=="compare" || kind=="verify","mode");
#ifdef SHINKEI_EVENTS
    pulse::mode=sparse?pulse::skip:pulse::dense;
#else
    check(kind=="free" || kind=="ability","build with SHINKEI_EVENTS");
#endif
    decoder d(argv[1],threads,!free_text || sparse,think);
    int k=0;
    while (std::getline(std::cin,line)) {
        if (free_text) {
#ifdef SHINKEI_EVENTS
            pulse::reset();
#endif
            check(!line.empty() && line.find('\t')==std::string::npos,"bad question");
            if (think) d.deliberate(k,line);
            else d.generate(k,line,ability);
#ifdef SHINKEI_EVENTS
            if (sparse) pulse::validate();
#endif
        }
#ifdef SHINKEI_EVENTS
        else compare(d,k,line,kind=="verify");
#endif
        ++k;
    }
    check(k==(ability?6:free_text?8:kind=="verify"?1:6),"unexpected case count");
} catch (const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
