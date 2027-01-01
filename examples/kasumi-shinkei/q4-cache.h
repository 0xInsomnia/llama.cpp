#pragma once
#include "int8-cache.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

namespace shinkei::lab {

// Layout v1 follows the Q6_K matrix subsequence in the pinned GGUF tensor
// table, excluding embeddings. The Java owner adds a 32-byte digest.
struct q4_cache {
    static constexpr size_t length=929525760;
    static constexpr ggml_type format=GGML_TYPE_Q4_K;
    struct entry {
        ggml_tensor * src;
        size_t offset, stride;
        ggml_tensor * dst=nullptr;
    };
    static std::vector<entry> layout(ggml_context * weights) {
        std::vector<entry> rows;
        size_t offset=0;
        for (auto * w=ggml_get_first_tensor(weights);w;w=ggml_get_next_tensor(weights,w)) {
            if (w->type!=GGML_TYPE_Q6_K || !std::strcmp(w->name,"model.embeddings.weight")) continue;
            if (!w->data || !ggml_is_contiguous(w) || w->ne[0]<256 || w->ne[0]>9728 ||
                w->ne[0]%256 || w->ne[1]<=0 || w->ne[1]>151936 || w->ne[1]%16 ||
                w->ne[2]!=1 || w->ne[3]!=1) throw std::runtime_error("Matrice Q6_K non compatibile");
            const size_t stride=ggml_row_size(format,w->ne[0]);
            rows.push_back({w,offset,stride});
            offset+=stride*w->ne[1];
        }
        if (rows.size()!=99 || offset!=length || !ggml_get_type_traits_cpu(format)->vec_dot)
            throw std::runtime_error("Formato Q4_K incompatibile");
        return rows;
    }
    static void build(const char * path,ggml_context * weights,const std::atomic<bool> & stop,
                      const std::function<bool(int)> & progress) {
        auto jobs=layout(weights);
        local_fd output(path,O_WRONLY);
        struct stat st{};
        if (fstat(output.fd,&st) || !S_ISREG(st.st_mode) || st.st_size!=0)
            throw std::runtime_error("Richiesto file temporaneo vuoto");
        const auto unpack=ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float;
        if (!unpack) throw std::runtime_error("Conversione Q6_K non disponibile");
        ggml_quantize_init(format);
        // Keep only small row tiles in memory. Join at most three workers
        // per slice before releasing source pages or reporting to Java.
        constexpr int tile=16, slice=8192, threads=3;
        struct scratch {
            std::vector<float> fp=std::vector<float>(tile*9728);
            std::vector<uint8_t> codes=std::vector<uint8_t>(tile*9728);
        };
        scratch buffers[threads];
        int reported=-1;
        for (const auto & job:jobs) {
            auto * src=job.src;
            const int cols=int(src->ne[0]), rows=int(src->ne[1]);
            for (int first=0;first<rows;first+=slice) {
                int end=std::min(first+slice,rows);
                std::atomic<int> next{first};
                std::atomic<bool> failed{false};
                auto work=[&](int worker) {
                    auto & b=buffers[worker];
                    while (!failed.load() && !stop.load()) {
                        int row=next.fetch_add(tile);
                        if (row>=end) return;
                        unpack(static_cast<const uint8_t *>(src->data)+row*src->nb[1],b.fp.data(),tile*cols);
                        size_t size=ggml_quantize_chunk(format,b.fp.data(),b.codes.data(),0,tile,cols,nullptr);
                        if (size!=tile*job.stride) { failed=true; return; }
                        for (size_t pos=0;pos<size;) {
                            ssize_t put=pwrite(output.fd,b.codes.data()+pos,size-pos,
                                              off_t(job.offset+row*job.stride+pos));
                            if (put<0 && errno==EINTR) continue;
                            if (put<=0) { failed=true; return; }
                            pos+=size_t(put);
                        }
                    }
                };
                std::thread pool[threads-1];
                try {
                    for (int j=1;j<threads;j++) pool[j-1]=std::thread(work,j);
                    work(0);
                } catch (...) {
                    failed=true;
                    for (auto & t:pool) if (t.joinable()) t.join();
                    throw;
                }
                for (auto & t:pool) t.join();
                if (failed.load()) throw std::runtime_error("Scrittura Q4 fallita. Controlla lo spazio libero.");
                int done=int(100*(job.offset+end*job.stride)/length);
                if (stop.load() || (done!=reported && !progress(done)))
                    throw std::runtime_error("Conversione Q4 interrotta");
                reported=done;
            }
            discard_original(src);
        }
        if (fstat(output.fd,&st) || st.st_size!=off_t(length))
            throw std::runtime_error("Cache Q4 incompleta");
    }

    void * ptr=MAP_FAILED;
    q4_cache(const char * path,ggml_context * ctx,ggml_context * weights,ggml_cgraph * head,
             const std::array<ggml_cgraph *,4> & bodies) {
        auto jobs=layout(weights);
        local_fd input(path,O_RDONLY);
        struct stat st{};
        if (fstat(input.fd,&st) || !S_ISREG(st.st_mode) || st.st_size!=off_t(length+32))
            throw std::runtime_error("Dimensione cache Q4 errata");
        // Resolve every consumer before changing a single graph. Prefill
        // and decode use the same replacement and share one mapping.
        std::vector<std::pair<ggml_tensor *,ggml_tensor *>> bindings;
        for (auto & job:jobs) {
            auto * w=job.src;
            job.dst=ggml_new_tensor_2d(ctx,format,w->ne[0],w->ne[1]);
            ggml_set_name(job.dst,w->name);
            const bool output=!std::strcmp(w->name,"lm_head.weight");
            auto bind=[&](ggml_cgraph * g) {
                int matches=0;
                for (int j=0;j<ggml_graph_n_nodes(g);j++) {
                    auto * op=ggml_graph_node(g,j);
                    if (op->op==GGML_OP_MUL_MAT && op->src[0]==w) {
                        ++matches;
                        bindings.emplace_back(op,job.dst);
                    }
                }
                if (matches!=int(output==(g==head)))
                    throw std::runtime_error("Collegamento Q4 inatteso");
            };
            bind(head);
            for (auto * g:bodies) bind(g);
        }
        ptr=mmap(nullptr,length,PROT_READ,MAP_PRIVATE,input.fd,0);
        if (ptr==MAP_FAILED) throw std::runtime_error("Impossibile aprire Q4");
        for (auto & job:jobs) job.dst->data=static_cast<uint8_t *>(ptr)+job.offset;
        for (const auto & bind:bindings) bind.first->src[0]=bind.second;
    }
    q4_cache(const q4_cache &)=delete;
    ~q4_cache() { if (ptr!=MAP_FAILED) munmap(ptr,length); }
};
} // namespace shinkei::lab
