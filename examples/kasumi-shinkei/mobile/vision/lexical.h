#pragma once
// Experimental CPU-only greedy projection for the pinned Italian chat.
// Keep every Latin token, control, UTF-8 fragment, symbol and punctuation.
// A full projection can wake the other scripts for the rest of the answer.
namespace lexical {
constexpr int size=248320;
constexpr int width=2560;
static vector<int> keep,rest;
static bool enabled=false,full=true,locked=false;
static int ticks=0,partial=0;
static int64_t omitted=0;
static atomic<int> cursor{0};

// Unknown and broken byte sequences are always retained.
static bool other_script(const char * data,int n) {
    auto p=reinterpret_cast<const unsigned char *>(data);
    bool other=false;
    for(int i=0;i<n;){
        unsigned c=p[i++];
        if(c<128)continue;
        if(c<194 || c>244)return false;
        int left=c<224?1:c<240?2:3;
        c&=(1u<<(6-left))-1;
        if(i+left>n)return false;
        while(left--){
            if((p[i]&192)!=128)return false;
            c=(c<<6)|(p[i++]&63);
        }
        // Only well-defined blocks of writing systems are eligible.
        if((c>=0x370 && c<0x1d00) || (c>=0x3040 && c<=0x318f) ||
           (c>=0x3400 && c<=0x9fff) || (c>=0xac00 && c<=0xd7af) ||
           (c>=0xf900 && c<=0xfaff) || (c>=0x20000 && c<=0x323af)) other=true;
    }
    return other;
}
static void begin(const llama_vocab * v,bool request,const string & text) {
    enabled=false;
    ticks=partial=0;
    omitted=0;
    locked=false;
    full=true;
    if(!request || llama_vocab_n_tokens(v)!=size || other_script(text.data(),int(text.size())))return;
    string lower=text;
    for(char & c:lower)if(c>='A'&&c<='Z')c+='a'-'A';
    for(auto marker:{"traduc","traduz","translat","giappon","cines","russo","russa","arab","corean","greco","cirillic"})
        if(lower.find(marker)!=string::npos)return;
    // The verified GGUF is the same across sessions. Store only token IDs.
    if(keep.empty()){
        vector<int> a,b;
        char buf[2048];
        for(int i=0;i<size;i++){
            int n=llama_token_to_piece(v,i,buf,sizeof buf,0,false);
            bool spare=n>0 && n<=int(sizeof buf) && !llama_vocab_is_eog(v,i) &&
                !llama_vocab_is_control(v,i) && other_script(buf,n);
            (spare?b:a).push_back(i);
        }
        keep.swap(a);rest.swap(b);
    }
    enabled=!rest.empty();
}
// Called by the single decoder between synchronous evaluations.
// A weak lead calls for another full scan on the next step.
static void observe(const float * logits,int winner,int step) {
    if(!enabled)return;
    if(full && !locked){
        for(int j:rest)if(logits[j]>=logits[winner]-4.f){locked=true;break;}
    }
    full=locked || (step+1)%8==0;
    if(!full)for(int j:keep)if(j!=winner && logits[j]>=logits[winner]-.5f){full=true;break;}
    cursor.store(0,memory_order_relaxed);
}
static void project(ggml_tensor * dst,int ith,int nth,void *) {
    auto * w=dst->src[0];
    auto * x=static_cast<const float *>(dst->src[1]->data);
    auto * out=static_cast<float *>(dst->data);
    auto * base=static_cast<const uint8_t *>(w->data);
    auto * tr=ggml_get_type_traits_cpu(w->type);
    alignas(64) uint8_t q[2*width];
    ggml_get_type_traits_cpu(tr->vec_dot_type)->from_float(x,q,width);
    bool sparse=enabled && !full;
    if(!ith){
        ++ticks;
        if(sparse){++partial;omitted+=int(rest.size());}
    }
    // Disjoint ID lists avoid writing the same logits from different threads.
    if(sparse)for(int j=int(rest.size())*ith/nth;j<int(rest.size())*(ith+1)/nth;j++)
        out[rest[j]]=-INFINITY;
    int total=sparse?int(keep.size()):size;
    constexpr int tile=512;
    for(int start;(start=cursor.fetch_add(tile,memory_order_relaxed))<total;){
        int end=min(total,start+tile);
        for(int j=start;j<end;j++){
            int id=sparse?keep[j]:j;
            tr->vec_dot(width,out+id,0,base+size_t(id)*w->nb[1],0,q,0,1);
        }
    }
}
}
extern "C" ggml_tensor * __real_ggml_mul_mat_ext(ggml_context *,ggml_tensor *,ggml_tensor *,ggml_tensor *,ggml_tensor *);
extern "C" ggml_tensor * __wrap_ggml_mul_mat_ext(ggml_context * ctx,ggml_tensor * w,ggml_tensor * x,ggml_tensor * a,ggml_tensor * b){
    auto stock=[&](){return __real_ggml_mul_mat_ext(ctx,w,x,a,b);};
    if(!lexical::enabled || !pulse::generating || a || b || !w || !x ||
        w->type!=GGML_TYPE_Q6_K || w->ne[0]!=lexical::width || w->ne[1]!=lexical::size ||
        ggml_nrows(w)!=lexical::size || x->type!=GGML_TYPE_F32 || x->ne[0]!=lexical::width ||
        ggml_nrows(x)!=1 || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
        (strcmp(w->name,"token_embd.weight") && strcmp(w->name,"output.weight")))return stock();
    auto * tr=ggml_get_type_traits_cpu(w->type);
    if(!tr->vec_dot || tr->vec_dot_type!=GGML_TYPE_Q8_K ||
        !ggml_get_type_traits_cpu(tr->vec_dot_type)->from_float ||
        ggml_row_size(tr->vec_dot_type,lexical::width)>2*lexical::width)return stock();
    ggml_tensor * args[]={w,x};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,lexical::size,1,1,1,args,2,lexical::project,GGML_N_TASKS_MAX,nullptr);
}
