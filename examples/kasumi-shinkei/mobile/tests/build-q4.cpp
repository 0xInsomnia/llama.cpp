// Host fixture. Write a new payload only, leaving the trailing digest to the caller.
#define SHINKEI_JNI
#include "../../decode.cpp"
#include "../../q4-cache.h"

int main(int argc,char ** argv) try {
    if (argc!=3) throw std::runtime_error("usage: build-q4 think.gguf new-payload");
    int fd=open(argv[1],O_RDONLY);
    if (fd<0) throw std::runtime_error("model");
    weights w(fd);
    close(fd);
    ggml_cpu_init();
    int out=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);
    if (out<0) throw std::runtime_error("choose a new path");
    close(out);
    std::atomic<bool> stop{false};
    lab::q4_cache::build(argv[2],w.tensors.get(),stop,[](int n){std::cerr<<n<<"%\n";return true;});
} catch(const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
