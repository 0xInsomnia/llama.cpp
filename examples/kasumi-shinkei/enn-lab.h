#pragma once
#include "layer-probe.h"
#include <memory>
#include <string>
#include <cstdio>
#if defined(__ANDROID__) || defined(SHINKEI_NN_TEST)
#include <dlfcn.h>
// Use the NDK's declarations for dynamic binding, including on API 28.
// No NNAPI call site directly links a newer symbol.
#define NN_COMPATIBILITY_LIBRARY_BUILD
#include <android/NeuralNetworks.h>
#undef NN_COMPATIBILITY_LIBRARY_BUILD
#endif

namespace shinkei::lab {

// NNAPI FC uses one scale per tensor. This is intentionally separate
// from the block-scaled INT8 used by the CPU experiment.
struct driver_fixture {
    int cols,rows,zero,divisor=2;
    float xs=0,ws=0,ys=0;
    std::vector<uint8_t> weights,inputs;
    std::vector<int> expected;
    std::vector<float> q6;
    double norm=0;
    int value(uint8_t v) const { return zero ? int(v)-128 : (v<128 ? int(v) : int(v)-256); }
    // One CPU thread, same prequantized bytes and output scale as NNAPI.
    // Time the row dots and output conversion. Validate outside the timer.
    void cpu(int s,uint8_t * dest) const {
        const auto * a=inputs.data()+s*cols;
        for (int i=0;i<rows;i++) {
            const auto * w=weights.data()+i*cols;
            int sum=0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            auto shift=vdupq_n_u8(uint8_t(zero));
            int32x4_t lo=vdupq_n_s32(0),hi=lo;
            auto load=[&](const uint8_t * p) {
                return vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p),shift));
            };
            for (int j=0;j<cols;j+=32) {
                lo=vdotq_s32(lo,load(a+j),load(w+j));
                hi=vdotq_s32(hi,load(a+j+16),load(w+j+16));
            }
            sum=vaddvq_s32(vaddq_s32(lo,hi));
#else
            for (int j=0;j<cols;j++) sum+=value(a[j])*value(w[j]);
#endif
            dest[i]=uint8_t(zero+int(std::round(double(sum)/divisor)));
        }
    }

    driver_fixture(const layer_probe::record & r,int nr,int nc,bool u8,const std::atomic<bool> & stop)
        : cols(nc),rows(nr),zero(u8 ? 128 : 0),
          weights(size_t(rows)*cols),inputs(samples*cols),expected(samples*rows),q6(samples*rows) {
        const auto * type=ggml_get_type_traits_cpu(r.weight->type);
        auto unpack=ggml_get_type_traits(r.weight->type)->to_float;
        auto convert=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
        if (!unpack || !convert || !type->vec_dot || type->vec_dot_type!=GGML_TYPE_Q8_K)
            throw std::runtime_error("Formato di riferimento non disponibile");
        auto guard=[&](){ if (stop.load()) throw std::runtime_error("Interrotto"); };
        auto row=[&](int i) {
            return static_cast<const uint8_t *>(r.weight->data)+i*r.weight->nb[1];
        };
        // Read only the requested prefix of each row. No full-size NNAPI buffer.
        std::vector<float> fp(cols);
        float px=0,pw=0;
        for (const auto & x:r.xs)
            for (int j=0;j<cols;j++) px=std::max(px,std::abs(x[j]));
        for (int i=0;i<rows;i++) {
            guard();
            unpack(row(i),fp.data(),cols);
            for (float v:fp) pw=std::max(pw,std::abs(v));
        }
        xs=scale_for(px);
        ws=scale_for(pw);
        auto pack=[&](const float * f,float scale,uint8_t * dest) {
            for (int b=0;b<cols;b+=tile) {
                vector128 bytes;
                pack_row(f+b,scale,bytes);
                for (int j=0;j<tile;j++) dest[b+j]=uint8_t(int(bytes[j])+zero);
            }
        };
        for (int i=0;i<rows;i++) {
            guard();
            unpack(row(i),fp.data(),cols);
            pack(fp.data(),ws,weights.data()+i*cols);
        }
        std::vector<uint64_t> tmp((ggml_row_size(GGML_TYPE_Q8_K,cols)+7)/8);
        int peak=0;
        for (int s=0;s<samples;s++) {
            auto * input=inputs.data()+s*cols;
            pack(r.xs[s].data(),xs,input);
            convert(r.xs[s].data(),tmp.data(),cols);
            for (int i=0;i<rows;i++) {
                guard();
                // 9728 * 127 * 127 fits in int32.
                int sum=0;
                for (int j=0;j<cols;j++) sum+=value(input[j])*value(weights[i*cols+j]);
                expected[s*rows+i]=sum;
                peak=std::max(peak,std::abs(sum));
                float & y=q6[s*rows+i];
                type->vec_dot(cols,&y,0,row(i),0,tmp.data(),0,1);
                norm+=double(y)*y;
            }
        }
        if (!peak || !(norm>0) || !std::isfinite(norm)) throw std::runtime_error("Ingressi NNAPI degeneri");
        while (peak>127*divisor) divisor*=2;
        ys=(xs*ws)*divisor;
        if (!(ys>0) || !std::isfinite(ys)) throw std::runtime_error("Scala NNAPI non valida");
        for (int & v:expected) v=int(std::round(double(v)/divisor));
        // A constant output must never pass the one-code tolerance.
        for (int s=0;s<samples;s++) {
            auto pair=std::minmax_element(expected.begin()+s*rows,expected.begin()+(s+1)*rows);
            if (*pair.second-*pair.first<8) throw std::runtime_error("Dinamica di uscita insufficiente");
        }
    }
};

#if defined(__ANDROID__) || defined(SHINKEI_NN_TEST)
// Resolve optional functions at runtime to preserve the app's API 28 floor.
// Only the explicit single-device compilation entry point is bound.
// Do not unload a vendor runtime between calls. It may still own
// background threads or callbacks after a synchronous operation returns.
inline void * nn_library() {
    static void * const handle=dlopen("libneuralnetworks.so",RTLD_NOW|RTLD_LOCAL);
    return handle;
}
struct nn_api {
    void * handle=nn_library();
#define SHINKEI_FN(name) decltype(&ANeuralNetworks##name) name=handle ? \
    reinterpret_cast<decltype(&ANeuralNetworks##name)>(dlsym(handle,"ANeuralNetworks" #name)) : nullptr
    SHINKEI_FN(_getDeviceCount);
    SHINKEI_FN(_getDevice);
    SHINKEI_FN(Device_getName);
    SHINKEI_FN(Device_getType);
    SHINKEI_FN(Device_getFeatureLevel);
    SHINKEI_FN(Model_create);
    SHINKEI_FN(Model_free);
    SHINKEI_FN(Model_addOperand);
    SHINKEI_FN(Model_setOperandValue);
    SHINKEI_FN(Model_addOperation);
    SHINKEI_FN(Model_identifyInputsAndOutputs);
    SHINKEI_FN(Model_finish);
    SHINKEI_FN(Model_getSupportedOperationsForDevices);
    SHINKEI_FN(Compilation_createForDevices);
    SHINKEI_FN(Compilation_free);
    SHINKEI_FN(Compilation_setTimeout);
    SHINKEI_FN(Compilation_finish);
    SHINKEI_FN(Execution_create);
    SHINKEI_FN(Execution_setInput);
    SHINKEI_FN(Execution_setOutput);
    SHINKEI_FN(Execution_compute);
    SHINKEI_FN(Execution_free);
    SHINKEI_FN(Execution_setTimeout);
    SHINKEI_FN(Execution_setMeasureTiming);
    SHINKEI_FN(Execution_getDuration);
#undef SHINKEI_FN
    bool ready() const {
        return _getDeviceCount && _getDevice && Device_getName && Device_getType &&
            Model_create && Model_free && Model_addOperand && Model_setOperandValue &&
            Model_addOperation && Model_identifyInputsAndOutputs && Model_finish &&
            Model_getSupportedOperationsForDevices && Compilation_createForDevices &&
            Compilation_free && Compilation_finish && Execution_create && Execution_free &&
            Execution_setInput && Execution_setOutput && Execution_compute;
    }
};
struct nn_error {
    const char * phase;
    int rc;
};
inline void nn_check(int rc,const char * phase) { if (rc) throw nn_error{phase,rc}; }
inline double nn_median(std::vector<double> & v) {
    std::sort(v.begin(),v.end());
    return (v[v.size()/2]+v[(v.size()-1)/2])*0.5;
}
inline std::string nn_ms(double v) {
    char buf[64];
    std::snprintf(buf,sizeof buf,"%.3f ms",v);
    return buf;
}

inline std::string enn_run(const layer_probe::record & rec,int variant,int rows,int cols,
                           int batch,const std::atomic<bool> & stop) {
    nn_api nn;
    if (!nn.ready()) return "N/D · API di selezione dispositivo assente";
    uint32_t count=0;
    if (nn._getDeviceCount(&count)) return "N/D · elenco dispositivi non disponibile";
    const ANeuralNetworksDevice * device=nullptr;
    for (uint32_t i=0;i<count && i<64;i++) {
        ANeuralNetworksDevice * d=nullptr;
        const char * name=nullptr;
        int32_t type=0;
        if (nn._getDevice(i,&d) || !d || nn.Device_getName(d,&name) || !name || nn.Device_getType(d,&type)) continue;
        if (type==ANEURALNETWORKS_DEVICE_ACCELERATOR && !std::strcmp(name,"enn")) { device=d; break; }
    }
    if (!device) return "N/D · acceleratore enn assente";
    int64_t level=0;
    if (nn.Device_getFeatureLevel && nn.Device_getFeatureLevel(device,&level)) level=0;
    bool conv=variant>=2, u8=(variant&1)!=0;
    auto guard=[&](){ if (stop.load()) throw std::runtime_error("Interrotto"); };
    guard();
    const auto prepare=timer::now();
    driver_fixture f(rec,rows,cols,u8,stop);
    std::vector<int32_t> bias(f.rows,0);
    const int outputs=batch*f.rows;
    std::vector<uint8_t> out(outputs);
    const auto start=timer::now();
    ANeuralNetworksModel * m=nullptr;
    nn_check(nn.Model_create(&m),"creazione");
    std::unique_ptr<ANeuralNetworksModel,decltype(nn.Model_free)> model(m,nn.Model_free);
    const int q=u8 ? ANEURALNETWORKS_TENSOR_QUANT8_ASYMM : ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED;
    uint32_t n=uint32_t(f.cols),r=uint32_t(f.rows);
    uint32_t in[]={1,1,uint32_t(batch),n},w[]={r,1,1,n},y[]={1,1,uint32_t(batch),r},fc[]={r,n};
    auto add=[&](int code,uint32_t rank,const uint32_t * dims,float scale,int zero) {
        const ANeuralNetworksOperandType op{code,rank,dims,scale,zero};
        nn_check(nn.Model_addOperand(m,&op),"tipo tensore");
    };
    add(q,conv ? 4 : 2,conv ? in : in+2,f.xs,f.zero);
    add(q,conv ? 4 : 2,conv ? w : fc,f.ws,f.zero);
    add(ANEURALNETWORKS_TENSOR_INT32,1,&r,f.xs*f.ws,0);
    nn_check(nn.Model_setOperandValue(m,1,f.weights.data(),f.weights.size()),"pesi");
    nn_check(nn.Model_setOperandValue(m,2,bias.data(),bias.size()*sizeof(int32_t)),"bias");
    int32_t scalars[]={ANEURALNETWORKS_PADDING_VALID,1,1,ANEURALNETWORKS_FUSED_NONE};
    const uint32_t operands=conv ? 7 : 4;
    for (uint32_t j=3;j<operands;j++) {
        add(ANEURALNETWORKS_INT32,0,nullptr,0,0);
        nn_check(nn.Model_setOperandValue(m,j,&scalars[conv ? j-3 : 3],sizeof(int32_t)),"parametri");
    }
    add(q,conv ? 4 : 2,conv ? y : y+2,f.ys,f.zero);
    const uint32_t input[]={0,1,2,3,4,5,6};
    nn_check(nn.Model_addOperation(m,conv ? ANEURALNETWORKS_CONV_2D : ANEURALNETWORKS_FULLY_CONNECTED,
                                   operands,input,1,&operands),"operazione");
    nn_check(nn.Model_identifyInputsAndOutputs(m,1,input,1,&operands),"ingressi e uscite");
    nn_check(nn.Model_finish(m),"chiusura modello");
    bool supported=false;
    nn_check(nn.Model_getSupportedOperationsForDevices(m,&device,1,&supported),"interrogazione enn");
    if (!supported) return "NO · operazione non supportata da enn";
    guard();
    ANeuralNetworksCompilation * c=nullptr;
    nn_check(nn.Compilation_createForDevices(m,&device,1,&c),"selezione enn");
    std::unique_ptr<ANeuralNetworksCompilation,decltype(nn.Compilation_free)> compilation(c,nn.Compilation_free);
    if (nn.Compilation_setTimeout && level>=30) nn.Compilation_setTimeout(c,8000000000ULL);
    nn_check(nn.Compilation_finish(c),"compilazione enn");
    const double setup=std::chrono::duration<double,std::milli>(timer::now()-start).count();
    std::vector<double> wall,hw,drv,cpu;
    std::vector<uint8_t> cpu_out(outputs);
    double error=0,warm=0;
    int max_diff=0;
    for (int step=-1;step<3*samples;step++) {
        guard();
        // A single projection rotates across the four captures. A batch
        // uses each capture once, in chronological order, in one call.
        int s=step<0 || batch==samples ? 0 : (step+1)%samples;
        auto run_cpu=[&]() {
            auto begin=timer::now();
            for (int j=0;j<batch;j++) f.cpu(s+j,cpu_out.data()+j*f.rows);
            double dt=std::chrono::duration<double,std::milli>(timer::now()-begin).count();
            if (step>=0) cpu.push_back(dt);
            for (int i=0;i<outputs;i++)
                if (f.value(cpu_out[i])!=f.expected[s*f.rows+i])
                    throw std::runtime_error("Prodotto CPU INT8 non valido");
        };
        bool cpu_first=step<0 || (step+step/samples)%2==0;
        if (cpu_first) run_cpu();
        std::fill(out.begin(),out.end(),uint8_t(128+f.zero));
        auto t=timer::now();
        ANeuralNetworksExecution * e=nullptr;
        nn_check(nn.Execution_create(c,&e),"creazione esecuzione");
        std::unique_ptr<ANeuralNetworksExecution,decltype(nn.Execution_free)> execution(e,nn.Execution_free);
        if (nn.Execution_setTimeout && level>=30) nn.Execution_setTimeout(e,2000000000ULL);
        bool timing=nn.Execution_getDuration && nn.Execution_setMeasureTiming &&
                    nn.Execution_setMeasureTiming(e,true)==ANEURALNETWORKS_NO_ERROR;
        nn_check(nn.Execution_setInput(e,0,nullptr,f.inputs.data()+s*f.cols,batch*f.cols),"ingresso");
        nn_check(nn.Execution_setOutput(e,0,nullptr,out.data(),out.size()),"uscita");
        nn_check(nn.Execution_compute(e),"esecuzione enn");
        double elapsed=std::chrono::duration<double,std::milli>(timer::now()-t).count();
        if (step<0) warm=elapsed;
        else {
            wall.push_back(elapsed);
            if (timing) for (int k:{ANEURALNETWORKS_DURATION_ON_HARDWARE,ANEURALNETWORKS_DURATION_IN_DRIVER}) {
                uint64_t ns=UINT64_MAX;
                if (!nn.Execution_getDuration(e,k,&ns) && ns!=UINT64_MAX && ns>0)
                    (k==ANEURALNETWORKS_DURATION_ON_HARDWARE ? hw : drv).push_back(ns/1e6);
            }
        }
        for (int i=0;i<outputs;i++) {
            int v=f.value(out[i]);
            max_diff=std::max(max_diff,std::abs(v-f.expected[s*f.rows+i]));
            if (step>=0) {
                double d=double(v)*f.ys-f.q6[s*f.rows+i];
                error+=d*d;
            }
        }
        execution.reset();
        if (!cpu_first) run_cpu();
        if (max_diff>1) return "SCARTATO · errore massimo "+std::to_string(max_diff)+" codici rispetto alla CPU";
    }
    guard();
    char detail[160];
    std::snprintf(detail,sizeof detail," · delta max %d · L2 da Q6_K %.3f%%",max_diff,100*std::sqrt(error/(3*batch*f.norm)));
    const double duration=nn_median(wall),reference=nn_median(cpu);
    if (!(duration>0 && reference>0)) return "SCARTATO · tempo non misurabile";
    char speed[200];
    std::snprintf(speed,sizeof speed," · per vettore enn %.2f µs / CPU %.2f µs · tempo enn/CPU %.3f×",
                  duration*1000/batch,reference*1000/batch,duration/reference);
    return "OK · "+nn_ms(duration)+" · HW "+(hw.size()==wall.size() ? nn_ms(nn_median(hw)) : "n.d.")+
        " · driver "+(drv.size()==wall.size() ? nn_ms(nn_median(drv)) : "n.d.")+detail+
        "\nCPU 1 thread, stessi dati "+nn_ms(reference)+speed+
        "\nPreparazione CPU "+nn_ms(std::chrono::duration<double,std::milli>(start-prepare).count())+
        " · compilazione "+nn_ms(setup)+" · avvio "+nn_ms(warm);
}
#endif

inline std::string driver_trial(const layer_probe::record & rec,int variant,int rows,int cols,
                                int batch,const std::atomic<bool> & stop) {
    // Limit dimensions independently of the Java caller. All prefixes end
    // on a Q6_K block boundary. The former 2560 x 9728 graph is disallowed.
    static_assert(samples==4 && width>=512 && intermediate>=4096);
    const bool tiny=rows==128 && cols==256;
    const bool supported=tiny || (rows==256 && cols==512) ||
        (rows==512 && (cols==1024 || cols==2048 || cols==4096));
    if (!supported || variant<0 || variant>3 || (batch!=1 && batch!=samples) ||
        (variant>=2 && (!tiny || batch!=1)))
        throw std::runtime_error("Dimensioni o formato enn non ammessi");
#if defined(__ANDROID__) || defined(SHINKEI_NN_TEST)
    try { return enn_run(rec,variant,rows,cols,batch,stop); }
    catch (const nn_error & e) {
        return std::string("ERRORE · ")+e.phase+" · codice NNAPI "+std::to_string(e.rc);
    }
#else
    (void)rec; (void)stop;
    return "N/D · NNAPI assente su questo sistema";
#endif
}
} // namespace shinkei::lab
