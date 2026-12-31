#pragma once
#include "layer-probe.h"
#include "event-stripes.h"
#include <memory>

namespace shinkei::lab {

// Full down projection. Learn one permutation within each 128-column
// quantization block from T8 and T16. Validate and time only T24 and T32.
struct ffn_lab {
    static constexpr int n=intermediate, parts=n/tile, rows=width/tile;
    using order=std::array<uint8_t,tile>;
    using vector=std::array<float,width>;
    const layer_probe::record & r;
    const std::atomic<bool> & stop;
    std::array<order,parts> perm{};
    std::vector<tile_data> plain;
    std::vector<event_stripes> stripes;
    std::vector<float> weight_scale;
    std::array<event_list,parts> lists;
    std::array<vector128,parts> activations;
    std::array<float,parts> scales;
    std::atomic<int> next{0};
    bool grouped=false, suffix=false;
    void guard() const {
        if (stop.load(std::memory_order_relaxed)) throw std::runtime_error("Interrotto");
    }
    ffn_lab(const layer_probe::record & data,const std::atomic<bool> & flag,const order * history=nullptr,bool keep_plain=true)
        : r(data),stop(flag),plain(keep_plain ? parts*rows : 0),stripes(parts*rows),weight_scale(parts*rows) {
        suffix=history!=nullptr;
        static_assert(samples==4 && n%tile==0 && width%tile==0);
        const auto unpack=ggml_get_type_traits(r.weight->type)->to_float;
        if (!unpack) throw std::runtime_error("Q6_K non disponibile");
        for (int b=0;b<parts;b++) {
            if (history) { perm[b]=history[b]; continue; }
            vector128 x,y;
            encode(r.xs[0].data()+b*tile,x);
            encode(r.xs[1].data()+b*tile,y);
            for (int j=0;j<tile;j++) perm[b][j]=uint8_t(j);
            auto key=[&](int j) {
                return (x[j]!=0)*2+(y[j]!=0);
            };
            std::stable_sort(perm[b].begin(),perm[b].end(),[&](int j,int k){return key(j)<key(k);});
        }
        const auto * src=static_cast<const uint8_t *>(r.weight->data);
        std::vector<float> fp(size_t(tile)*n);
        tile_data temporary;
        for (int t=0;t<rows;t++) {
            guard();
            for (int i=0;i<tile;i++)
                unpack(src+(t*tile+i)*r.weight->nb[1],fp.data()+i*n,n);
            for (int b=0;b<parts;b++) {
                const int k=t*parts+b;
                float peak=0;
                for (int i=0;i<tile;i++)
                    for (int j=0;j<tile;j++) peak=std::max(peak,std::abs(fp[i*n+b*tile+j]));
                weight_scale[k]=scale_for(peak);
                auto & packed=keep_plain ? plain[k] : temporary;
                for (int i=0;i<tile;i++)
                    pack_row(fp.data()+i*n+b*tile,weight_scale[k],packed[i]);
                stripes[k].pack(packed,perm[b]);
            }
        }
    }

    void prepare(int s,int path) { prepare_input(r.xs.at(s).data(),path); }
    void prepare_input(const float * x,int path) {
        grouped=path>=2;
        if (!grouped && plain.empty()) throw std::runtime_error("Matrice densa non disponibile");
        for (int b=0;b<parts;b++) {
            scales[b]=encode(x+b*tile,activations[b]);
            if (grouped) {
                const auto a=activations[b];
                for (int j=0;j<tile;j++) activations[b][j]=a[perm[b][j]];
                if (suffix) lists[b].prepare_suffix(activations[b],path==3);
                else lists[b].prepare(activations[b],path==3);
            }
        }
        next.store(0);
    }
    static void worker(ggml_tensor * dst,const ggml_tensor *,int,int,void * data) {
        auto & job=*static_cast<ffn_lab *>(data);
        while (!job.stop.load(std::memory_order_relaxed)) {
            int t=job.next.fetch_add(1);
            if (t>=rows) return;
            auto * out=static_cast<float *>(dst->data)+t*tile;
            std::fill_n(out,tile,0.f);
            for (int b=0;b<parts;b++) {
                integers sums;
                const int k=t*parts+b;
                if (job.grouped) job.stripes[k].project(job.lists[b],sums);
                else dot_rows(job.plain[k],job.activations[b],sums);
                float scale=job.scales[b]*job.weight_scale[k];
                for (int i=0;i<tile;i++) out[i]+=float(sums[i])*scale;
            }
        }
    }
    static int silent(const vector128 & a) {
        int count=0;
        for (int j=0;j<tile;j+=4) count+=!(a[j] || a[j+1] || a[j+2] || a[j+3]);
        return count;
    }

    static std::array<double,15> measure(const layer_probe::record & data,const std::atomic<bool> & flag,
                                          ggml_threadpool_t pool) {
        auto start=timer::now();
        ffn_lab job(data,flag);
        std::array<double,15> result{};
        result[9]=std::chrono::duration<double,std::milli>(timer::now()-start).count();
        std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({2u<<20,nullptr,false}),ggml_free);
        if (!ctx || !pool) throw std::runtime_error("Memoria insufficiente");
        auto * x=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,n);
        auto * ref=ggml_mul_mat(ctx.get(),data.weight,x);
        auto * shape=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,width);
        auto * alt=ggml_map_custom1(ctx.get(),shape,worker,GGML_N_TASKS_MAX,&job);
        auto * g6=ggml_new_graph_custom(ctx.get(),8,false);
        auto * g8=ggml_new_graph_custom(ctx.get(),8,false);
        ggml_build_forward_expand(g6,ref);
        ggml_build_forward_expand(g8,alt);
        // Verify each integer before dequantization, including short/silent groups.
        for (int s:{2,3}) {
            job.guard();
            job.prepare(s,1);
            const auto dense_x=job.activations;
            job.prepare(s,3);
            for (int b=0;b<parts;b++) {
                result[6]+=silent(dense_x[b]);
                result[7]+=event_list::groups-job.lists[b].count;
                event_list all;
                all.prepare(job.activations[b],false);
                int zeros=silent(job.activations[b]);
                if (job.lists[b].count+(zeros>=event_list::minimum ? zeros : 0)!=all.count)
                    throw std::runtime_error("Conteggio gruppi non valido");
                for (int t=0;t<rows;t++) {
                    integers a,complete,sparse;
                    const int k=t*parts+b;
                    dot_rows(job.plain[k],dense_x[b],a);
                    job.stripes[k].project(all,complete);
                    job.stripes[k].project(job.lists[b],sparse);
                    if (a!=complete || a!=sparse) throw std::runtime_error("Proiezioni INT8 diverse");
                    result[10]+=tile;
                }
            }
        }
        for (int c:{6,7}) result[c]*=100.0/(2*n/4);
        double error=0,norm=0;
        for (int threads:{1,5}) {
            auto p6=ggml_graph_plan(g6,threads,pool);
            auto p8=ggml_graph_plan(g8,threads,pool);
            std::vector<uint8_t> work(std::max(p6.work_size,p8.work_size));
            p6.work_data=p8.work_data=work.data();
            std::array<std::array<double,8>,4> times{};
            for (int round=0;round<5;round++) for (int s:{2,3}) {
                vector y[4];
                for (int k=0;k<4;k++) {
                    job.guard();
                    // Balance position and direction separately for both inputs.
                    const int path=(round+(s==2 ? k : 3-k))%4;
                    start=timer::now();
                    if (path==0) std::memcpy(x->data,data.xs[s].data(),n*sizeof(float));
                    else job.prepare(s,path);
                    if (ggml_graph_compute(path==0 ? g6 : g8,path==0 ? &p6 : &p8)!=GGML_STATUS_SUCCESS)
                        throw std::runtime_error("Errore di proiezione FFN");
                    auto dt=std::chrono::duration<double,std::milli>(timer::now()-start).count();
                    job.guard();
                    if (round) times[path][2*(round-1)+s-2]=dt;
                    std::memcpy(y[path].data(),(path==0 ? ref : alt)->data,width*sizeof(float));
                }
                if (y[1]!=y[2] || y[1]!=y[3]) throw std::runtime_error("Uscite INT8 diverse");
                if (!round && threads==5) for (int i=0;i<width;i++) {
                    double diff=double(y[0][i])-y[1][i];
                    error+=diff*diff;
                    norm+=double(y[0][i])*y[0][i];
                }
            }
            // Slots 0..10 keep the old layout. 11 and 12 are the
            // matched all-group control. 13 and 14 count paired wins.
            if (threads==5) for (int j=0;j<8;j++) {
                result[13]+=times[3][j]<times[2][j];
                result[14]+=times[3][j]<times[1][j];
            }
            for (auto & a:times) std::sort(a.begin(),a.end());
            auto med=[&](int path) {return (times[path][3]+times[path][4])*.5;};
            int offset=threads==1 ? 0 : 3;
            result[offset]=med(0);
            result[offset+1]=med(1);
            result[offset+2]=med(3);
            result[threads==1 ? 11 : 12]=med(2);
        }
        if (!(norm>0) || !std::isfinite(error+norm)) throw std::runtime_error("Misura FFN non valida");
        result[8]=100*std::sqrt(error/norm);
        return result;
    }
};
} // namespace shinkei::lab
