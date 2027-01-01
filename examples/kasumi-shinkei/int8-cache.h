#pragma once
#include "projection-lab.h"
#include <cerrno>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace shinkei::lab {

// Layout v1: four Q8_0 down projections, then row-major output tiles.
// The Java owner binds the name to the verified GGUF hash and appends a digest.
static_assert(sizeof(packed_tile)==16400 && alignof(packed_tile)==16);
constexpr size_t down_bytes=2560u*(9728/32)*34;
constexpr size_t packed_bytes=4*down_bytes+(151936/tile)*blocks*sizeof(packed_tile);
static_assert(packed_bytes==495176640);
struct local_fd {
    int fd;
    local_fd(const char * path,int flags) : fd(open(path,flags|O_CLOEXEC|O_NOFOLLOW)) {
        if (fd<0) throw std::runtime_error("File della cache non accessibile");
    }
    ~local_fd() { close(fd); }
    local_fd(const local_fd &)=delete;
    void append(const void * src,size_t len) {
        auto * data=static_cast<const uint8_t *>(src);
        while (len) {
            ssize_t n=write(fd,data,len);
            if (n<0 && errno==EINTR) continue;
            if (n<=0) throw std::runtime_error("Scrittura INT8 fallita. Controlla lo spazio libero.");
            data+=n;
            len-=n;
        }
    }
};
struct packed_mapping {
    void * ptr;
    const size_t skip,length;
    explicit packed_mapping(const char * path,bool head_only):
            skip(head_only ? 4*down_bytes : 0),length(packed_bytes-skip) {
        static_assert(4*down_bytes%65536==0);
        local_fd input(path,O_RDONLY);
        struct stat st{};
        if (fstat(input.fd,&st) || !S_ISREG(st.st_mode) || st.st_size!=off_t(packed_bytes+32))
            throw std::runtime_error("Dimensione cache INT8 errata");
        ptr=mmap(nullptr,length,PROT_READ,MAP_PRIVATE,input.fd,skip);
        if (ptr==MAP_FAILED) throw std::runtime_error("Impossibile aprire la cache INT8");
    }
    packed_mapping(const packed_mapping &)=delete;
    ~packed_mapping() { munmap(ptr,length); }
};

// Only complete pages of the replaced tensors. Keep shared edge pages live.
// This releases our mappings' physical pages, without evicting the OS file cache.
inline void discard_original(const ggml_tensor * src) {
#if defined(MADV_DONTNEED)
    long page=sysconf(_SC_PAGESIZE);
    if (page<=0) return;
    auto ptr=reinterpret_cast<uintptr_t>(src->data);
    auto first=(ptr+page-1)/page*page;
    auto end=(ptr+ggml_nbytes(src))/page*page;
    if (end>first) madvise(reinterpret_cast<void *>(first),end-first,MADV_DONTNEED);
#else
    (void)src;
#endif
}

inline ggml_tensor * down_source(ggml_context * weights,int i) {
    auto name="model.layers."+std::to_string(32+i)+".mlp.down_proj.weight";
    auto * src=ggml_get_tensor(weights,name.c_str());
    if (!src || src->type!=GGML_TYPE_Q6_K || src->ne[0]!=9728 || src->ne[1]!=cols ||
        src->ne[2]!=1 || src->ne[3]!=1 || !ggml_is_contiguous(src))
        throw std::runtime_error("Matrice interna incompatibile");
    return src;
}

inline void build_cache(const char * path,ggml_context * weights,ggml_tensor * head,
                        const std::atomic<bool> & stop) {
    if (!head || head->type!=GGML_TYPE_Q6_K || head->ne[0]!=cols || head->ne[1]!=151936 ||
        head->ne[2]!=1 || head->ne[3]!=1 || !ggml_is_contiguous(head))
        throw std::runtime_error("Uscita non compatibile");
    local_fd output_file(path,O_WRONLY);
    struct stat st{};
    if (fstat(output_file.fd,&st) || !S_ISREG(st.st_mode) || st.st_size!=0)
        throw std::runtime_error("Richiesto file temporaneo vuoto");
    const auto dequant=ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float;
    const auto convert=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    if (!dequant || !convert || ggml_row_size(GGML_TYPE_Q8_0,9728)*cols!=down_bytes)
        throw std::runtime_error("Formato INT8 incompatibile");
    auto check=[&](){ if (stop.load()) throw std::runtime_error("Conversione interrotta"); };
    std::vector<float> row(9728);
    std::vector<uint8_t> quantized(down_bytes/cols);
    for (int i=0;i<4;i++) {
        auto * src=down_source(weights,i);
        for (int j=0;j<cols;j++) {
            check();
            dequant(static_cast<const uint8_t *>(src->data)+j*src->nb[1],row.data(),9728);
            convert(row.data(),quantized.data(),9728);
            output_file.append(quantized.data(),quantized.size());
        }
        discard_original(src);
    }
    projection_job packer(head,stop,static_cast<const packed_tile *>(nullptr));
    packer.scratch.resize(size_t(tile)*cols);
    std::unique_ptr<packed_tile[]> slab(new packed_tile[blocks]());
    for (int i=0;i<head->ne[1];i+=tile) {
        check();
        packer.pack_into(i,0,slab.get());
        output_file.append(slab.get(),blocks*sizeof(packed_tile));
    }
    discard_original(head);
    check();
    if (lseek(output_file.fd,0,SEEK_CUR)!=off_t(packed_bytes))
        throw std::runtime_error("File INT8 incompleto");
}
} // namespace shinkei::lab
