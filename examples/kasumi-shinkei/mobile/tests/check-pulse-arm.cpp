// Static ARM64 parity test. Real weights, synthetic inputs with quiet groups.
// Check the integrated kernel against an independent 127-tick simulation.
#define SHINKEI_JNI
#include "../../decode.cpp"

int main(int argc,char ** argv) try {
    if (argc!=2) throw std::runtime_error("usage: check-pulse-arm think.gguf");
    int fd=open(argv[1],O_RDONLY);
    if (fd<0) throw std::runtime_error("model");
    engine model(fd,5,1024,false,false,false,window_path::adaptive,true);
    close(fd);
    model.enable_pulses(true);
    int matched=0;
    for (auto & stage:model.pulses->stages) {
        auto & job=*stage.job;
        std::array<float,intermediate> x{};
        for (int b=0;b<lab::ffn_lab::parts;b++) for (int j=0;j<lab::tile;j++) {
            int k=b*lab::tile+job.perm[b][j];
            if (j/4>=b%33) x[k]=float((k*131+17)%255-127);
        }
        lab::integers dense{},sparse{},tick{};
        job.prepare_input(x.data(),3);
        auto m=std::make_unique<lab::matrix>();
        for (int b=0;b<lab::ffn_lab::parts;b++) {
            const auto & a=job.activations[b];
            lab::event_list full;
            full.prepare(a,false);
            for (int t=0;t<lab::ffn_lab::rows;t++) {
                const auto & weights=job.stripes[t*lab::ffn_lab::parts+b];
                weights.project(full,dense);
                weights.project(job.lists[b],sparse);
                if (dense!=sparse) throw std::runtime_error("sparse mismatch");
                for (int r=0;r<lab::tile;r++) for (int j=0;j<lab::tile;j++)
                    m->row[r][j]=weights.weights[(r/64)*32+j/4][4*(r%64)+j%4];
                m->transpose();
                lab::latency(*m,a,tick);
                if (dense!=tick) throw std::runtime_error("tick mismatch");
                matched+=lab::tile;
            }
        }
    }
    std::printf("PASS %d integer sums for each method\n",matched);
} catch(const std::exception & x) {
    std::fprintf(stderr,"%s\n",x.what());
    return 1;
}
