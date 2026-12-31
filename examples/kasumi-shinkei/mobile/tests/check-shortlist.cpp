// Greedy output only. Score the vocabulary with a smaller projection, then
// recompute the 64 best candidates with their original Q6_K rows.
#define SHINKEI_JNI
#include "../../decode.cpp"
#include <sstream>
#include <thread>

namespace {
constexpr int k=64;
using tick=std::chrono::steady_clock;
struct sample {
    std::array<float,width> x;
    int winner;
    float value;
};
struct output {
    ggml_tensor * w=nullptr;
    ggml_tensor * scores=nullptr;
    ggml_cgraph * graph=nullptr;
    ggml_cplan plan{};
    std::vector<uint8_t> work;
    std::vector<uint8_t> bytes;
    void init(ggml_context * ctx,engine & e,ggml_tensor * x,ggml_type type) {
        auto * old=e.logits->src[0];
        if (old->type!=GGML_TYPE_Q6_K || old->ne[0]!=width || old->ne[1]!=vocab ||
            !ggml_is_contiguous(old) || vocab%16) throw std::runtime_error("head shape");
        w=old;
        if (type!=old->type) {
            ggml_quantize_init(type);
            // Metadata only for the derived weights. One writable vector per format.
            ggml_set_no_alloc(ctx,true);
            w=ggml_new_tensor_2d(ctx,type,width,vocab);
            ggml_set_no_alloc(ctx,false);
            bytes.resize(ggml_nbytes(w));
            w->data=bytes.data();
            std::atomic<int> next{0};
            std::atomic<bool> bad{false};
            auto convert=[&]() {
                std::vector<float> fp(16*width);
                for (;;) {
                    int r=next.fetch_add(16);
                    if (r>=vocab) return;
                    auto * src=static_cast<const uint8_t *>(old->data)+r*old->nb[1];
                    ggml_get_type_traits(old->type)->to_float(src,fp.data(),16*width);
                    if (ggml_quantize_chunk(type,fp.data(),bytes.data()+r*w->nb[1],0,16,width,nullptr)!=16*w->nb[1])
                        bad=true;
                }
            };
            std::vector<std::thread> helpers;
            for (int i=0;i<4;i++) helpers.emplace_back(convert);
            convert();
            for (auto & t:helpers) t.join();
            if (bad) throw std::runtime_error("pack");
        }
        scores=ggml_mul_mat(ctx,w,x);
        graph=ggml_new_graph_custom(ctx,8,false);
        ggml_build_forward_expand(graph,scores);
        plan=ggml_graph_plan(graph,e.active,e.pool.get());
        work.resize(plan.work_size);
        plan.work_data=work.data();
    }
    const float * compute() {
        if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) throw std::runtime_error("head");
        return static_cast<const float *>(scores->data);
    }
};
std::vector<int> parse(const std::string & line) {
    std::istringstream src(line);
    std::vector<int> ids;
    int id;
    while (src>>id) {
        if (id<0 || id>=vocab) throw std::runtime_error("bad token");
        ids.push_back(id);
    }
    if (!src.eof() || ids.empty()) throw std::runtime_error("bad input");
    return ids;
}
struct ranking {
    const float * v;
    bool operator()(int i,int j) const {return v[i]>v[j] || (v[i]==v[j] && i<j);}
};
struct pick {
    int first,final;
    float score;
};
pick shortlist(const float * v,const ggml_tensor * old,const float * x) {
    std::array<int,k> ids;
    ranking better{v};
    for (int i=0;i<k;i++) ids[i]=i;
    std::make_heap(ids.begin(),ids.end(),better);
    for (int i=k;i<vocab;i++) if (better(i,ids.front())) {
        std::pop_heap(ids.begin(),ids.end(),better);
        ids.back()=i;
        std::push_heap(ids.begin(),ids.end(),better);
    }
    int first=*std::min_element(ids.begin(),ids.end(),better);
    // Sorted row order also resolves exact ties in favor of the smaller ID.
    std::sort(ids.begin(),ids.end());
    alignas(64) std::array<uint8_t,2*width> q{};
    if (ggml_row_size(GGML_TYPE_Q8_K,width)>q.size()) throw std::runtime_error("scratch");
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x,q.data(),width);
    auto dot=ggml_get_type_traits_cpu(old->type)->vec_dot;
    pick best{first,-1,-INFINITY};
    for (int id:ids) {
        auto * row=static_cast<const uint8_t *>(old->data)+id*old->nb[1];
        float f;
        dot(width,&f,0,row,0,q.data(),0,1);
        if (!std::isfinite(f)) throw std::runtime_error("nonfinite dot");
        if (f>best.score) {best.score=f;best.final=id;}
    }
    return best;
}
// Greedy end-to-end check. The replay buffer is written inside the callback
// before engine::run reads it. No ID from the baseline is ever forced.
int live(engine & e,ggml_type type) {
    std::string line;
    std::getline(std::cin,line);
    auto warm=parse(line);
    e.run(warm,3,false,[](int,int){return true;});
    arena ctx(ggml_init({2u<<20,nullptr,false}),ggml_free);
    if (!ctx) throw std::runtime_error("arena");
    auto * x=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,width);
    auto * old=e.logits->src[0];
    output candidate;
    candidate.init(ctx.get(),e,x,type);
    struct result {
        double seconds,decode,head;
        int64_t faults;
        int changed;
        std::vector<int> ids;
    };
    auto generate=[&](const std::vector<int> & prompt,bool compact,int limit) {
        e.logits->src[0]=compact?candidate.w:old;
        e.active=0;
        e.prepare();
        result r{};
        r.ids.resize(limit);
        int n=0;
        auto start=tick::now(),first=start,last=start;
        e.run(prompt,limit,false,[&](int id,int) {
            if (id<0) return true;
            auto before=tick::now();
            int choice=id;
            if (compact) {
                auto selected=shortlist(static_cast<const float *>(e.logits->data),old,
                                        static_cast<const float *>(e.features->data));
                if (selected.first!=id) throw std::runtime_error("first choice");
                choice=selected.final;
                r.changed+=(choice!=id);
            }
            if (choice==151645 || choice==151643) throw std::runtime_error("early EOS");
            r.ids[n]=choice;
            last=tick::now();
            if (!n) first=last;
            else {
                r.head+=e.phases[1]*1e-9+std::chrono::duration<double>(last-before).count();
                r.faults+=e.phases[2]+e.phases[3];
            }
            n++;
            return true;
        },r.ids.data());
        if (n!=limit || !std::equal(r.ids.begin(),r.ids.end()-1,e.processed.begin()+prompt.size()))
            throw std::runtime_error("feedback");
        r.seconds=std::chrono::duration<double>(last-start).count();
        r.decode=std::chrono::duration<double>(last-first).count();
        e.logits->src[0]=old;
        return r;
    };
    generate(warm,true,3);
    generate(warm,false,3);
    int s=0;
    std::cout<<"sample,pass,mode,total,decode,head,faults,corrections,ids\n";
    while (std::getline(std::cin,line) && line.find('|')==std::string::npos) {
        auto prompt=parse(line);
        std::array<std::vector<int>,2> prior;
        for (int pass=0;pass<4;pass++) {
            bool b=bool(s%2)^(pass==1 || pass==2);
            auto r=generate(prompt,b,24);
            if (pass<2) prior[b]=r.ids;
            else if (prior[b]!=r.ids) throw std::runtime_error("nonrepeatable");
            std::cout<<s+1<<','<<pass+1<<','<<(b?'B':'A')<<','<<r.seconds<<','<<r.decode<<','
                     <<r.head<<','<<r.faults<<','<<r.changed<<',';
            for (size_t j=0;j<r.ids.size();j++) std::cout<<(j?" ":"")<<r.ids[j];
            std::cout<<std::endl;
        }
        ++s;
    }
    std::cerr<<"PASS: feedback and repeated choices, prompts="<<s<<std::endl;
    return s==4?0:1;
}
}
int main(int argc,char ** argv) try {
    if (argc!=2 && argc!=3) throw std::runtime_error("usage: check-shortlist MODEL.gguf [--live|--live-q2] < prompts.ids");
    auto close=[](FILE * f){std::fclose(f);};
    std::unique_ptr<FILE,decltype(close)> f(std::fopen(argv[1],"rb"),close);
    if (!f) throw std::runtime_error("model");
    engine e(fileno(f.get()),5,512,false,false);
    if (argc==3) {
        if (!std::strcmp(argv[2],"--live-q2")) return live(e,GGML_TYPE_Q2_K);
        if (std::strcmp(argv[2],"--live")) throw std::runtime_error("option");
        return live(e,GGML_TYPE_Q4_0);
    }
    std::string line;
    std::getline(std::cin,line); // skip the calibration prompt
    std::vector<sample> data;
    int prompts=0;
    while (std::getline(std::cin,line)) {
        auto at=line.find('|');
        auto prompt=parse(line.substr(0,at));
        auto target=at==std::string::npos?std::vector<int>{}:parse(line.substr(at+1));
        int n=target.empty()?24:int(target.size());
        size_t begin=data.size();
        e.run(prompt,n,false,[&](int id,int) {
            if (id>=0) {
                data.emplace_back();
                auto & row=data.back();
                std::memcpy(row.x.data(),e.features->data,width*sizeof(float));
                row.winner=id;
                row.value=static_cast<const float *>(e.logits->data)[id];
            }
            return true;
        },target.empty()?nullptr:target.data());
        if (data.size()!=begin+n) throw std::runtime_error("short run");
        ++prompts;
    }
    if (prompts!=10 || data.size()!=190) throw std::runtime_error("expected CheckPruningInputs");
    arena ctx(ggml_init({8u<<20,nullptr,false}),ggml_free);
    if (!ctx) throw std::runtime_error("arena");
    auto * x=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,width);
    constexpr ggml_type types[]={GGML_TYPE_Q6_K,GGML_TYPE_Q4_0,GGML_TYPE_Q2_K,GGML_TYPE_Q4_K};
    std::array<output,4> out;
    std::memcpy(x->data,data[0].x.data(),width*sizeof(float));
    for (int i=0;i<4;i++) {
        out[i].init(ctx.get(),e,x,types[i]);
        out[i].compute();
        std::cerr<<ggml_type_name(types[i])<<" bytes="<<ggml_nbytes(out[i].w)+(i?k*out[0].w->nb[1]:0)<<std::endl;
    }
    std::cout<<"input,round,position,type,ns,rank,initial_match,final_match\n";
    constexpr int order[]={0,1,3,2};
    for (int rep=0;rep<2;rep++) for (int i=0;i<int(data.size());i++) {
        const auto & row=data[i];
        std::memcpy(x->data,row.x.data(),width*sizeof(float));
        std::array<pick,4> choices;
        std::array<int64_t,4> times;
        std::array<int,4> positions;
        for (int pos=0;pos<4;pos++) {
            int m=(order[rep?3-pos:pos]+i)%4;
            positions[m]=pos;
            auto start=tick::now();
            auto * v=out[m].compute();
            if (m) choices[m]=shortlist(v,out[0].w,row.x.data());
            else {
                int id=engine::greedy(v);
                choices[m]={id,id,v[id]};
            }
            times[m]=std::chrono::duration_cast<std::chrono::nanoseconds>(tick::now()-start).count();
        }
        for (int m=0;m<4;m++) {
            const auto & c=choices[m];
            auto * v=static_cast<const float *>(out[m].scores->data);
            int rank=1;
            for (int j=0;j<vocab;j++) {
                if (!std::isfinite(v[j])) throw std::runtime_error("nonfinite logit");
                rank+=ranking{v}(j,row.winner);
            }
            if (c.first!=engine::greedy(v) || (!m && rank!=1) ||
                ((rank<=k)!=(c.final==row.winner)) ||
                (rank<=k && std::memcmp(&row.value,&c.score,sizeof(float))))
                throw std::runtime_error("candidate or exact score mismatch");
            std::cout<<i+1<<','<<rep+1<<','<<positions[m]+1<<','<<ggml_type_name(types[m])<<','
                     <<times[m]<<','<<rank<<','<<(c.first==row.winner)<<','<<(c.final==row.winner)<<'\n';
        }
    }
    std::cerr<<"PASS: checked ranks and rescored winners against original logits\n";
} catch(const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
