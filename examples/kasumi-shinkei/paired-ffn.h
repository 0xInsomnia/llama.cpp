#pragma once
#include "ffn-lab.h"
#include <sys/resource.h>

namespace shinkei::lab {

// One nonzero bit per activation at T1..16. Freeze the permutation before
// recording the evaluation set. Zeros are still checked on every new input.
struct event_history {
    std::array<uint16_t,tile> seen{};
    void add(const vector128 & a) {
        for (int j=0;j<tile;j++) seen[j]=uint16_t((seen[j]<<1)|(a[j]!=0));
    }
    ffn_lab::order order() const {
        ffn_lab::order result;
        for (int j=0;j<tile;j++) result[j]=uint8_t(j);
        std::stable_sort(result.begin(),result.end(),[&](int i,int j) {
            int n=__builtin_popcount(seen[i]),m=__builtin_popcount(seen[j]);
            return n!=m ? n<m : seen[i]<seen[j];
        });
        return result;
    }
};

struct paired_inputs {
    static constexpr int selected[]={2,3,35};
    static constexpr int count=16;
    using activation=std::array<float,intermediate>;
    using series=std::array<activation,count>;
    std::array<series,3> xs;
    std::array<std::array<event_history,ffn_lab::parts>,3> history{};
    int filled=0, calibrated=0;
    void append(const layer_probe & probe,int token) {
        if (token<=16) {
            if (token!=calibrated+1) throw std::runtime_error("Indice di calibrazione non valido");
            for (size_t i=0;i<xs.size();++i) {
                auto * x=static_cast<const float *>(probe.records.at(selected[i]).input->data);
                for (int b=0;b<ffn_lab::parts;b++) {
                    vector128 a;
                    encode(x+b*tile,a);
                    history[i][b].add(a);
                }
            }
            ++calibrated;
            return;
        }
        if (calibrated!=16) throw std::runtime_error("Calibrazione incompleta");
        if (token!=17+filled || filled>=count) throw std::runtime_error("Indice di raccolta non valido");
        for (size_t i=0;i<xs.size();++i) {
            const auto & record=probe.records.at(selected[i]);
            std::memcpy(xs[i][filled].data(),record.input->data,intermediate*sizeof(float));
        }
        ++filled;
    }
    std::array<ffn_lab::order,ffn_lab::parts> orders(int index) const {
        std::array<ffn_lab::order,ffn_lab::parts> out;
        for (size_t i=0;i<xs.size();++i) if (selected[i]==index && calibrated==16) {
            for (int b=0;b<ffn_lab::parts;b++) out[b]=history[i][b].order();
            return out;
        }
        throw std::runtime_error("Calibrazione non disponibile");
    }
    const series & get(int index) const {
        if (filled!=count) throw std::runtime_error("Raccolta incompleta");
        for (size_t i=0;i<xs.size();++i) if (selected[i]==index) return xs[i];
        throw std::runtime_error("Livello non disponibile");
    }
};

inline int64_t process_faults() {
    struct rusage u{};
    return getrusage(RUSAGE_SELF,&u)==0 ? u.ru_majflt : -1;
}

// A balanced block consists of B C C B or C B B C, on exactly one
// activation. Both paths use the same graph, packed weights and pool.
// Result rows hold B first-pair ns, C first-pair ns, B second-pair ns,
// C second-pair ns, major faults over all four calls, skipped quartets,
// first method (0 = B, 1 = C). No samples are discarded here.
inline std::vector<int64_t> paired_ffn(const layer_probe::record & data,
                                      const paired_inputs::series & xs,
                                      const std::atomic<bool> & stop,ggml_threadpool_t pool,const ffn_lab::order * history=nullptr) {
    constexpr int rounds=4;
    ffn_lab job(data,stop,history);
    std::vector<tile_data>().swap(job.plain);
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({2u<<20,nullptr,false}),ggml_free);
    if (!ctx || !pool) throw std::runtime_error("Risorse CPU mancanti");
    auto * shape=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,width);
    auto * dst=ggml_map_custom1(ctx.get(),shape,ffn_lab::worker,GGML_N_TASKS_MAX,&job);
    auto * graph=ggml_new_graph_custom(ctx.get(),8,false);
    ggml_build_forward_expand(graph,dst);
    auto plan=ggml_graph_plan(graph,5,pool);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data=work.data();

    std::vector<int64_t> result(xs.size()*rounds*7); // token-major, then round
    std::array<ffn_lab::vector,4> answers{};
    auto block=[&](const float * x,int first,int slot) {
        int64_t row[7]={};
        row[6]=first;
        job.guard();
        const int64_t before=process_faults();
        for (int j=0;j<4;j++) {
            job.guard();
            const int path=(j==0 || j==3) ? first : 1-first;
            const auto start=timer::now();
            job.prepare_input(x,2+path);
            const auto status=ggml_graph_compute(graph,&plan);
            const auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(timer::now()-start).count();
            job.guard();
            if (status!=GGML_STATUS_SUCCESS || job.next.load()<ffn_lab::rows || elapsed<=0)
                throw std::runtime_error("Misura B/C incompleta");
            row[2*(j/2)+path]=elapsed;
            if (path==1 && j<2) {
                for (const auto & list:job.lists) row[5]+=event_list::groups-list.count;
            }
            std::memcpy(answers[j].data(),dst->data,sizeof(float)*width);
        }
        const int64_t after=process_faults();
        row[4]=(before>=0 && after>=before) ? after-before : -1;
        for (int i=0;i<width;i++) {
            const float ref=answers[0][i];
            if (!std::isfinite(ref) || ref!=answers[1][i] || ref!=answers[2][i] || ref!=answers[3][i])
                throw std::runtime_error("Uscite B/C diverse o non finite");
        }
        if (slot>=0) std::copy_n(row,7,result.data()+7*slot);
    };
    for (int k=0;k<2;k++) block(data.xs[k].data(),k,-1);
    for (int round=0;round<rounds;round++) {
        for (int s=0;s<paired_inputs::count;s++) {
            const int token=round%2==0 ? s : paired_inputs::count-1-s;
            block(xs[token].data(),(token+round)%2,token*rounds+round);
        }
    }
    return result;
}
} // namespace shinkei::lab
