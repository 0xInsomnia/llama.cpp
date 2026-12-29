// Host-only NNAPI contract test. Never link or package this with Android.
#ifdef __ANDROID__
#error Host tests only
#endif
#define NN_COMPATIBILITY_LIBRARY_BUILD
#include <android/NeuralNetworks.h>
#include <cassert>
#include <cmath>
#include <cstring>
#include <cstdlib>

static bool scenario(const char * name) {
    const char * mode=std::getenv("SHINKEI_NN_CASE");
    return mode && std::strcmp(mode,name)==0;
}

struct ANeuralNetworksDevice { int index; };
static ANeuralNetworksDevice devices[3]={{0},{1},{2}};
struct ANeuralNetworksModel {
    int z=0,n=0,r=0,steps=0,batch=0;
    float x=0,w=0,y=0;
    const uint8_t * weights=nullptr;
    bool conv=false;
};
struct ANeuralNetworksCompilation { ANeuralNetworksModel * m; };
struct ANeuralNetworksExecution {
    ANeuralNetworksModel * m;
    const uint8_t * x=nullptr;
    uint8_t * y=nullptr;
};
extern "C" {
int ANeuralNetworks_getDeviceCount(uint32_t * n) { *n=3; return 0; }
int ANeuralNetworks_getDevice(uint32_t i,ANeuralNetworksDevice ** p) {
    assert(i<3); *p=&devices[i]; return 0;
}
int ANeuralNetworksDevice_getName(const ANeuralNetworksDevice * d,const char ** name) {
    *name=d->index==1 ? "unrelated" : "enn"; return 0;
}
int ANeuralNetworksDevice_getType(const ANeuralNetworksDevice * d,int32_t * k) {
    *k=d->index ? ANEURALNETWORKS_DEVICE_ACCELERATOR : ANEURALNETWORKS_DEVICE_CPU;
    return 0;
}
int ANeuralNetworksModel_create(ANeuralNetworksModel ** p) {
    *p=new ANeuralNetworksModel(); return 0;
}
void ANeuralNetworksModel_free(ANeuralNetworksModel * p) { delete p; }
int ANeuralNetworksModel_addOperand(ANeuralNetworksModel * m,const ANeuralNetworksOperandType * t) {
    int index=m->steps++;
    if (index==0) {
        m->conv=t->dimensionCount==4;
        assert(m->conv || t->dimensionCount==2);
        m->n=t->dimensions[t->dimensionCount-1];
        m->z=t->zeroPoint;
        m->x=t->scale;
        m->batch=t->dimensions[0];
        assert(m->batch==1 || (!m->conv && m->batch==4));
        assert(m->n==256 || m->n==512 || m->n==1024 || m->n==2048 || m->n==4096);
        if (m->conv) assert(m->n==256);
        if (scenario("drop") && !m->z && m->batch==4) assert(m->n<=512);
        if (scenario("drop") && m->z) assert(m->n<=1024);
        assert(t->type==(m->z==128 ? ANEURALNETWORKS_TENSOR_QUANT8_ASYMM : ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED));
    } else if (index==1) {
        m->w=t->scale;
        m->r=t->dimensions[0];
        assert(t->zeroPoint==m->z && t->dimensions[t->dimensionCount-1]==uint32_t(m->n));
        assert(m->r==(m->n==256 ? 128 : m->n==512 ? 256 : 512));
        assert(m->r*m->n<=2097152);
    } else if (index==2) {
        assert(t->type==ANEURALNETWORKS_TENSOR_INT32 && t->scale==m->x*m->w && t->zeroPoint==0);
    } else if (index==(m->conv ? 7 : 4)) {
        assert(t->dimensions[0]==uint32_t(m->batch));
        m->y=t->scale;
        assert(t->zeroPoint==m->z && t->dimensions[t->dimensionCount-1]==uint32_t(m->r));
    } else assert(t->type==ANEURALNETWORKS_INT32 && t->dimensionCount==0);
    return 0;
}
int ANeuralNetworksModel_setOperandValue(ANeuralNetworksModel * m,int32_t i,const void * b,size_t n) {
    if (i==1) { assert(n==size_t(m->n)*m->r); m->weights=static_cast<const uint8_t *>(b); }
    else if (i==2) {
        assert(n==size_t(m->r)*4);
        for (int j=0;j<m->r;j++) assert(static_cast<const int32_t *>(b)[j]==0);
    } else {
        assert(n==4);
        assert(*static_cast<const int32_t *>(b)==(!m->conv || i==6 ? 0 : i==3 ? 2 : 1));
    }
    return 0;
}
int ANeuralNetworksModel_addOperation(ANeuralNetworksModel * m,int32_t op,uint32_t n,
                                      const uint32_t * in,uint32_t k,const uint32_t * out) {
    assert(op==(m->conv ? ANEURALNETWORKS_CONV_2D : ANEURALNETWORKS_FULLY_CONNECTED));
    assert(n==(m->conv ? 7u : 4u) && k==1 && *out==n);
    for (uint32_t i=0;i<n;i++) assert(in[i]==i);
    return 0;
}
int ANeuralNetworksModel_identifyInputsAndOutputs(ANeuralNetworksModel * m,uint32_t a,const uint32_t * in,
                                                uint32_t b,const uint32_t * out) {
    assert(a==1 && b==1 && !*in && *out==uint32_t(m->steps-1)); return 0;
}
int ANeuralNetworksModel_finish(ANeuralNetworksModel * m) { assert(m->weights && m->y>0); return 0; }
int ANeuralNetworksModel_getSupportedOperationsForDevices(const ANeuralNetworksModel * m,
        const ANeuralNetworksDevice * const * list,uint32_t n,bool * supported) {
    assert(n==1 && list[0]==&devices[2]);
    *supported=!(m->n==256 && !m->conv && m->z==128 && !scenario("both") && !scenario("drop"));
    if (scenario("drop") && m->n==1024 && m->z) *supported=false;
    return 0;
}
int ANeuralNetworksCompilation_createForDevices(ANeuralNetworksModel * m,const ANeuralNetworksDevice * const * list,
        uint32_t n,ANeuralNetworksCompilation ** dst) {
    assert(n==1 && list[0]==&devices[2]);
    assert(!(m->n==256 && !m->conv && m->z==128 && !scenario("both") && !scenario("drop")));
    if (scenario("drop") && m->n==1024) assert(!m->z);
    *dst=new ANeuralNetworksCompilation{m}; return 0;
}
int ANeuralNetworksCompilation_finish(ANeuralNetworksCompilation * c) {
    auto m=c->m;
    if (scenario("fail") && m->n==512) return ANEURALNETWORKS_OP_FAILED;
    return m->n==256 && m->conv && !m->z ? ANEURALNETWORKS_OP_FAILED : 0;
}
void ANeuralNetworksCompilation_free(ANeuralNetworksCompilation * c) { delete c; }
int ANeuralNetworksExecution_create(ANeuralNetworksCompilation * c,ANeuralNetworksExecution ** e) {
    *e=new ANeuralNetworksExecution{c->m}; return 0;
}
void ANeuralNetworksExecution_free(ANeuralNetworksExecution * e) { delete e; }
int ANeuralNetworksExecution_setInput(ANeuralNetworksExecution * e,int32_t i,const ANeuralNetworksOperandType *,
                                     const void * b,size_t n) {
    assert(!i && n==size_t(e->m->n)*e->m->batch); e->x=static_cast<const uint8_t *>(b); return 0;
}
int ANeuralNetworksExecution_setOutput(ANeuralNetworksExecution * e,int32_t i,const ANeuralNetworksOperandType *,
                                      void * b,size_t n) {
    assert(!i && n==size_t(e->m->r)*e->m->batch); e->y=static_cast<uint8_t *>(b); return 0;
}
int ANeuralNetworksExecution_compute(ANeuralNetworksExecution * e) {
    const auto & m=*e->m;
    if (m.n==256 && m.conv && m.z) { std::memset(e->y,128,m.r); return 0; }
    for (int b=0;b<m.batch;b++) for (int i=0;i<m.r;i++) {
        const auto * w=m.weights+i*m.n;
        int sum=0;
        if (m.z) for (int j=0;j<m.n;j++) sum+=(int(e->x[b*m.n+j])-128)*(int(w[j])-128);
        else for (int j=0;j<m.n;j++) sum+=int(int8_t(e->x[b*m.n+j]))*int(int8_t(w[j]));
        e->y[b*m.r+i]=uint8_t(m.z+int(std::round(double(sum)*m.x*m.w/m.y)));
    }
    if (scenario("drop") && !m.z && m.n==512 && m.batch==4)
        e->y[4*m.r-1]^=32;  // A defect in the last element must reject this path.
    return 0;
}
}
