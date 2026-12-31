#pragma once
#include "gate-run.h"
#include <thread>

namespace {
using permutation=std::array<int32_t,intermediate>;
struct packed_layer {
    ggml_tensor * gate=nullptr,* up=nullptr,* down=nullptr;
    std::vector<uint8_t> a,b,c;
    thresholds cutoff{};

    void pack(ggml_context * ctx, const shinkei::lab::layer_probe::record & rec,
              const permutation & order,const thresholds & profile,ggml_type type,int layer) {
        auto copy_rows=[&](ggml_tensor * op,std::vector<uint8_t> & data) {
            if (op->op!=GGML_OP_MUL_MAT) throw std::runtime_error("projection");
            auto * w=op->src[0];
            if (w->type!=GGML_TYPE_Q4_K || w->ne[0]!=width || w->ne[1]!=intermediate ||
                !ggml_is_matrix(w) || !ggml_is_contiguous(w)) throw std::runtime_error("Q4_K rows");
            auto * dst=ggml_dup_tensor(ctx,w);
            data.resize(ggml_nbytes(w));
            dst->data=data.data();
            for (int j=0;j<intermediate;j++) {
                std::memcpy(data.data()+j*w->nb[1],
                    static_cast<const uint8_t *>(w->data)+order[j]*w->nb[1],w->nb[1]);
            }
            return dst;
        };
        for (int j=0;j<intermediate;j++) {
            cutoff[j]=profile[order[j]];
            if (!(cutoff[j]>0)) throw std::runtime_error("missing threshold");
        }
        gate=copy_rows(rec.input->src[0]->src[0],a);
        up=copy_rows(rec.input->src[1],b);
        auto * w=rec.weight;
        if (w->type!=GGML_TYPE_Q6_K || w->ne[0]!=intermediate || w->ne[1]!=width ||
            !ggml_is_matrix(w) || !ggml_is_contiguous(w)) throw std::runtime_error("Q6_K columns");
        down=ggml_new_tensor_2d(ctx,type,intermediate,width);
        c.resize(ggml_nbytes(down));
        down->data=c.data();
        // Channels cross quantization groups. Re-encode columns and measure the
        // extra error relative to the dequantized original, before any masking.
        ggml_quantize_init(type);
        std::atomic<int> next{0};
        std::atomic<bool> failed{false};
        std::array<double,width> error{},power{};
        auto convert=[&]() {
            thresholds original,reordered,decoded;
            for (;;) {
                int i=next.fetch_add(1);
                if (i>=width) break;
                auto * row=static_cast<const uint8_t *>(w->data)+i*w->nb[1];
                ggml_get_type_traits(w->type)->to_float(row,original.data(),intermediate);
                for (int j=0;j<intermediate;j++) reordered[j]=original[order[j]];
                auto * out=c.data()+i*down->nb[1];
                if (ggml_quantize_chunk(type,reordered.data(),out,0,1,intermediate,nullptr)!=down->nb[1]) {
                    failed=true;
                    break;
                }
                ggml_get_type_traits(type)->to_float(out,decoded.data(),intermediate);
                double se=0,p=0;
                for (int j=0;j<intermediate;j++) {
                    double x=reordered[j],d=x-decoded[j];
                    se+=d*d;
                    p+=x*x;
                }
                error[i]=se;
                power[i]=p;
            }
        };
        std::vector<std::thread> threads;
        for (int i=0;i<4;i++) threads.emplace_back(convert);
        convert();
        for (auto & t:threads) t.join();
        double se=0,p=0;
        for (int i=0;i<width;i++) {se+=error[i];p+=power[i];}
        if (failed || !(p>0) || !std::isfinite(se)) throw std::runtime_error("conversion");
        std::cerr<<"packed layer="<<layer<<" bytes="<<a.size()+b.size()+c.size()
                 <<" weight_l2="<<std::setprecision(10)<<std::sqrt(se/p)<<std::endl;
    }
};
struct layout {
    arena ctx{ggml_init({1u<<20,nullptr,true}),ggml_free};
    std::unique_ptr<packed_layer[]> data{new packed_layer[layers]};
    layout(engine & e,const thresholds * profile,const char * file,ggml_type type) {
        std::ifstream in(file,std::ios::binary);
        int count=0;
        for (int l=0;l<layers;l++) {
            permutation order;
            if (!ctx || !in.read(reinterpret_cast<char *>(order.data()),sizeof(order)))
                throw std::runtime_error("layout file");
            std::array<bool,intermediate> seen{};
            bool identity=true;
            for (int j=0;j<intermediate;j++) {
                int i=order[j];
                if (i<0 || i>=intermediate || seen[i]) throw std::runtime_error("permutation");
                seen[i]=true;
                identity&=i==j;
            }
            if (identity) continue;
            data[l].pack(ctx.get(),e.probe->records.at(l),order,profile[l],type,l+1);
            ++count;
        }
        if (!count || in.peek()!=EOF) throw std::runtime_error("layout size");
    }
};
}
