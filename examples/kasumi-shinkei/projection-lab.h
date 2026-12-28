#pragma once
#include "spike-lab.h"
#include <cstring>
#include <memory>

namespace shinkei::lab {

// This allocation is temporary and lives only in the extended benchmark.
// Keep one orientation. The single-thread spike probe needs both.
struct alignas(16) packed_tile {
    tile_data weights;
    float scale;
};

struct projection_job {
    const ggml_tensor * head;
    const std::atomic<bool> & stop;
    std::unique_ptr<packed_tile[]> owned;
    const packed_tile * tiles;
    std::vector<float> scratch;
    std::array<vector128,blocks> a;
    std::array<float,blocks> factors;
    std::atomic<int> next{0};
    std::atomic<bool> failed{false};
    bool packing=true;

    projection_job(const ggml_tensor * h,const std::atomic<bool> & flag,int threads)
        : head(h),stop(flag),owned(new packed_tile[size_t(h->ne[1]/tile)*blocks]),tiles(owned.get()),
          scratch(size_t(threads)*tile*cols) {}

    // A mapped file supplies the packed rows during ordinary INT8 inference.
    projection_job(const ggml_tensor * h,const std::atomic<bool> & flag,const packed_tile * data)
        : head(h),stop(flag),tiles(data),packing(false) {}

    void pack_into(int first,int tid,packed_tile * dst) {
        float * fp=scratch.data()+size_t(tid)*tile*cols;
        const auto dequant=ggml_get_type_traits(head->type)->to_float;
        const auto * src=static_cast<const uint8_t *>(head->data);
        for (int i=0;i<tile;i++)
            dequant(src+size_t(first+i)*head->nb[1],fp+i*cols,cols);
        for (int b=0;b<blocks;b++) {
            auto & t=dst[b];
            float peak=0;
            for (int i=0;i<tile;i++) {
                const float * row=fp+i*cols+b*tile;
                for (int j=0;j<tile;j++) peak=std::max(peak,std::abs(row[j]));
            }
            t.scale=scale_for(peak);
            if (!(t.scale>0)) throw std::runtime_error("Scala INT8 non valida");
            for (int i=0;i<tile;i++) {
                const float * row=fp+i*cols+b*tile;
                pack_row(row,t.scale,t.weights[i]);
            }
        }
    }

    void project(int first,float * out) const {
        std::fill_n(out,tile,0.f);
        integers sums;
        for (int b=0;b<blocks;b++) {
            const auto & t=tiles[(first/tile)*blocks+b];
            dot_rows(t.weights,a[b],sums);
            const float scale=t.scale*factors[b];
            for (int i=0;i<tile;i++) out[i]+=float(sums[i])*scale;
        }
    }

    static void worker(ggml_tensor * dst,const ggml_tensor *,int ith,int,void * data) noexcept {
        auto & job=*static_cast<projection_job *>(data);
        try {
            while (!job.stop.load(std::memory_order_relaxed) && !job.failed.load()) {
                const int first=job.next.fetch_add(tile,std::memory_order_relaxed);
                if (first>=job.head->ne[1]) break;
                if (job.packing) job.pack_into(first,ith,job.owned.get()+(first/tile)*blocks);
                else job.project(first,static_cast<float *>(dst->data)+first);
            }
        } catch (...) {
            // Never unwind through a GGML worker thread.
            job.failed.store(true);
        }
    }
};

struct full_result {
    double q6_ms, int8_ms, setup_ms, relative_error, matches, mib, threads;
};

inline full_result measure_full(ggml_tensor * head, const samples_t & xs,
                               const std::atomic<bool> & stop, int threads, ggml_threadpool_t pool) {
    if (!head || head->type!=GGML_TYPE_Q6_K || !ggml_is_contiguous(head) ||
        head->ne[0]!=cols || head->ne[1]!=151936 || head->ne[1]%tile ||
        head->ne[2]!=1 || head->ne[3]!=1 || threads<1 || threads>8 || !pool ||
        !ggml_get_type_traits(head->type)->to_float)
        throw std::runtime_error("Livello di uscita incompatibile");
    auto check=[&](){ if (stop.load()) throw std::runtime_error("Interrotto"); };
    check();
    const auto start=timer::now();
    projection_job job(head,stop,threads);
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({3u<<20,nullptr,false}),ggml_free);
    if (!ctx) throw std::runtime_error("Memoria insufficiente");
    // Isolate both graphs from chat state. Use the same model weights,
    // worker pool, active threads and Q6_K operation as normal decoding.
    auto * x=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,cols);
    auto * ref=ggml_mul_mat(ctx.get(),head,x);
    auto * shape=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,head->ne[1]);
    auto * alt=ggml_map_custom1(ctx.get(),shape,projection_job::worker,GGML_N_TASKS_MAX,&job);
    auto * q6=ggml_new_graph_custom(ctx.get(),8,false);
    auto * i8=ggml_new_graph_custom(ctx.get(),8,false);
    ggml_build_forward_expand(q6,ref);
    ggml_build_forward_expand(i8,alt);
    auto p6=ggml_graph_plan(q6,threads,pool);
    auto p8=ggml_graph_plan(i8,threads,pool);
    std::vector<uint8_t> work(std::max(p6.work_size,p8.work_size));
    p6.work_data=p8.work_data=work.data();

    auto run8=[&](){
        job.next.store(0);
        if (ggml_graph_compute(i8,&p8)!=GGML_STATUS_SUCCESS || job.failed.load())
            throw std::runtime_error("Calcolo INT8 non riuscito");
        check();
        if (job.next.load()<head->ne[1]) throw std::runtime_error("Proiezione incompleta");
    };
    run8();
    job.packing=false;
    const double setup=std::chrono::duration<double,std::milli>(timer::now()-start).count();
    constexpr int rounds=2;
    std::array<double,rounds*samples> t6{},t8{};
    double norm=0,error=0;
    int hits=0;
    for (int n=-1;n<rounds*samples;n++) {
        const auto & in=xs[n<0 ? 0 : n%samples];
        std::memcpy(x->data,in.data(),cols*sizeof(float));
        // Each of the four held-out inputs runs once in each order.
        for (int k=0;k<2;k++) {
            check();
            const bool use8=(n+n/samples+k)%2!=0;
            const auto begin=timer::now();
            if (use8) {
                for (int b=0;b<blocks;b++) job.factors[b]=encode(in.data()+b*tile,job.a[b]);
                run8();
            } else if (ggml_graph_compute(q6,&p6)!=GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Calcolo Q6_K non riuscito");
            }
            if (n>=0) (use8?t8:t6)[n]=std::chrono::duration<double,std::milli>(timer::now()-begin).count();
        }
        check();
        if (n<0 || n>=samples) continue;
        const auto * r=static_cast<const float *>(ref->data);
        const auto * a=static_cast<const float *>(alt->data);
        int top6=0,top8=0;
        for (int i=0;i<head->ne[1];i++) {
            const double diff=double(a[i])-r[i];
            error+=diff*diff;
            norm+=double(r[i])*r[i];
            if (r[i]>r[top6]) top6=i;
            if (a[i]>a[top8]) top8=i;
        }
        if (top6==top8) hits++;
    }
    if (!std::isfinite(error) || !std::isfinite(norm) || norm==0)
        throw std::runtime_error("Uscita non valida");
    auto median=[](auto & times){
        std::sort(times.begin(),times.end());
        const int half=times.size()/2;
        return (times[half-1]+times[half])*0.5;
    };
    return {median(t6),median(t8),setup,100.*std::sqrt(error/norm),double(hits),
            sizeof(packed_tile)*(head->ne[1]/tile)*blocks/1048576.,double(threads)};
}
} // namespace shinkei::lab
