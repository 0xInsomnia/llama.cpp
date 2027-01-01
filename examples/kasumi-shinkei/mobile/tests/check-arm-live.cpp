// Run twice with identical inputs and libraries, once with the Q4_K linker
// wrapper and once without it. Compare the output streams with cmp.
#define SHINKEI_JNI
#include "../../decode.cpp"

int main(int argc,char ** argv) try {
    if (argc!=3) throw std::runtime_error("usage: check-arm-live think.gguf verified-cache");
    int fd=open(argv[1],O_RDONLY);
    if (fd<0) throw std::runtime_error("model");
    const int replay[]={47,360};
    std::vector<float> first;
    for (int i=0;i<3;i++) {
        engine e(fd,5,1024,false,false,false,window_path::adaptive,true);
        if (i) e.attach_q4(argv[2],i==2);
        int emitted=0;
        e.run({151644},2,false,[&](int id,int) {
            if (id<0) return true;
            const auto * a=static_cast<const float *>(e.logits->data);
            if (i==1 && !emitted) first.assign(a,a+vocab);
            if (i==2 && !emitted && std::memcmp(first.data(),a,vocab*sizeof(float)))
                throw std::runtime_error("Q4 first logits");
            if (std::fwrite(a,sizeof(float),vocab,stdout)!=size_t(vocab))
                throw std::runtime_error("output");
            ++emitted;
            std::fprintf(stderr,"%c step=%d id=%d\n","AFG"[i],emitted,id);
            return true;
        },replay);
        if (emitted!=2 || (i==2 && (e.events->steps!=1 || !e.events->omitted)))
            throw std::runtime_error("steps");
    }
    close(fd);
    if (std::fflush(stdout)!=0) throw std::runtime_error("flush");
} catch (const std::exception & x) {
    std::fprintf(stderr,"%s\n",x.what());
    return 1;
}
