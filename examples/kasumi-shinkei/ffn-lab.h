#pragma once
#include "layer-probe.h"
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
    std::vector<matrix> mats;
    std::array<vector128,parts> activations;
    std::array<float,parts> scales;
    std::atomic<int> next{0};
    bool grouped=false;
    void guard() const {
        if (stop.load(std::memory_order_relaxed)) throw std::runtime_error("Interrotto");
    }
    ffn_lab(const layer_probe::record & data,const std::atomic<bool> & flag)
        : r(data),stop(flag),mats(size_t(parts)*rows) {
        static_assert(samples==4 && n%tile==0 && width%tile==0);
        const auto unpack=ggml_get_type_traits(r.weight->type)->to_float;
        if (!unpack) throw std::runtime_error("Q6_K non disponibile");
        for (int b=0;b<parts;b++) {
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
        for (int t=0;t<rows;t++) {
            guard();
            for (int i=0;i<tile;i++)
                unpack(src+(t*tile+i)*r.weight->nb[1],fp.data()+i*n,n);
            for (int b=0;b<parts;b++) {
                auto & w=mats[t*parts+b];
                float peak=0;
                for (int i=0;i<tile;i++)
                    for (int j=0;j<tile;j++) peak=std::max(peak,std::abs(fp[i*n+b*tile+j]));
                w.scale=scale_for(peak);
                for (int i=0;i<tile;i++) {
                    pack_row(fp.data()+i*n+b*tile,w.scale,w.row[i]);
                    for (int j=0;j<tile;j++)
                        w.groups[j/4][4*i+j%4]=w.row[i][perm[b][j]];
                }
            }
        }
    }

    void prepare(int s,bool use_groups) {
        grouped=use_groups;
        for (int b=0;b<parts;b++) {
            scales[b]=encode(r.xs[s].data()+b*tile,activations[b]);
            if (grouped) {
                const auto a=activations[b];
                for (int j=0;j<tile;j++) activations[b][j]=a[perm[b][j]];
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
                const auto & w=job.mats[t*parts+b];
                if (job.grouped) active_groups(w,job.activations[b],sums);
                else dense(w,job.activations[b],sums);
                float scale=job.scales[b]*w.scale;
                for (int i=0;i<tile;i++) out[i]+=float(sums[i])*scale;
            }
        }
    }
    static int silent(const vector128 & a) {
        int count=0;
        for (int j=0;j<tile;j+=4) count+=!(a[j] || a[j+1] || a[j+2] || a[j+3]);
        return count;
    }

    static std::array<double,11> measure(const layer_probe::record & data,const std::atomic<bool> & flag,
                                          ggml_threadpool_t pool) {
        auto start=timer::now();
        ffn_lab job(data,flag);
        std::array<double,11> result{};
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
            job.prepare(s,false);
            const auto dense_x=job.activations;
            job.prepare(s,true);
            for (int b=0;b<parts;b++) {
                result[6]+=silent(dense_x[b]);
                result[7]+=silent(job.activations[b]);
                for (int t=0;t<rows;t++) {
                    integers a,both;
                    const auto & w=job.mats[t*parts+b];
                    dense(w,dense_x[b],a);
                    active_groups(w,job.activations[b],both);
                    if (a!=both) throw std::runtime_error("Permutazione INT8 non valida");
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
            std::array<std::array<double,6>,3> times{};
            for (int round=0;round<4;round++) for (int s:{2,3}) {
                vector y[3];
                for (int k=0;k<3;k++) {
                    job.guard();
                    const int path=(k+round+s)%3;
                    start=timer::now();
                    if (path==0) std::memcpy(x->data,data.xs[s].data(),n*sizeof(float));
                    else job.prepare(s,path==2);
                    if (ggml_graph_compute(path==0 ? g6 : g8,path==0 ? &p6 : &p8)!=GGML_STATUS_SUCCESS)
                        throw std::runtime_error("Errore di proiezione FFN");
                    auto dt=std::chrono::duration<double,std::milli>(timer::now()-start).count();
                    job.guard();
                    if (round) times[path][2*(round-1)+s-2]=dt;
                    std::memcpy(y[path].data(),(path==0 ? ref : alt)->data,width*sizeof(float));
                }
                if (y[1]!=y[2]) throw std::runtime_error("Uscite INT8 diverse");
                if (!round && threads==5) for (int i=0;i<width;i++) {
                    double diff=double(y[0][i])-y[1][i];
                    error+=diff*diff;
                    norm+=double(y[0][i])*y[0][i];
                }
            }
            int offset=threads==1 ? 0 : 3;
            for (auto & a:times) {
                std::sort(a.begin(),a.end());
                result[offset++]=(a[2]+a[3])/2;
            }
        }
        if (!(norm>0) || !std::isfinite(error+norm)) throw std::runtime_error("Misura FFN non valida");
        result[8]=100*std::sqrt(error/norm);
        return result;
    }
};
} // namespace shinkei::lab
