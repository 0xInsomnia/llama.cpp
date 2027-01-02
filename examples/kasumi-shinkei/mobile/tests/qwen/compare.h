#pragma once
#include <iomanip>
struct trace {
    std::vector<float> logits;
    ids choices;
    long faults=0;
    int64_t skipped=0,bytes=0;
    double initial=0,decode=0;
};
static long faults() {
    rusage r{};
    check(getrusage(RUSAGE_SELF,&r)==0,"fault counter");
    return r.ru_majflt;
}
static trace run_case(decoder & d,ids & prompt,ids & ref,pulse::policy mode,int n) {
    d.reset();
    pulse::mode=mode;
    pulse::reset();
    trace r;
    r.logits.resize(size_t(n+1)*d.vocab);
    r.choices.reserve(n+1);
    auto begin=clock_tst::now();
    auto * p=d.run(prompt.data(),prompt.size());
    auto first=clock_tst::now();
    auto before=faults();
    for (int j=0;j<=n;j++) {
        if (j) p=d.run(&ref[j-1],1);
        r.choices.push_back(d.best(p));
        std::memcpy(&r.logits[size_t(j)*d.vocab],p,d.vocab*sizeof(float));
    }
    auto last=clock_tst::now();
    r.faults=faults()-before;
    r.initial=std::chrono::duration<double>(first-begin).count();
    r.decode=std::chrono::duration<double>(last-first).count();
    if (mode!=pulse::dense) {
        pulse::validate();
        check(pulse::stages[0].calls==n,"missing calls");
        r.skipped=pulse::avoided();
        r.bytes=pulse::avoided(true);
        check((mode==pulse::all)==(r.skipped==0),"counts");
    }
    return r;
}
static double log_z(const float * v,int size) {
    double max=*std::max_element(v,v+size),sum=0;
    for (int h=0;h<size;h++) sum+=std::exp(v[h]-max);
    return max+std::log(sum);
}
static void compare(decoder & d,int k,std::string line,bool verify) {
    auto sep=line.find('\t');
    check(sep!=std::string::npos,"expected question and answer");
    auto prompt=d.chat(line.substr(0,sep));
    std::string answer=line.substr(sep+1);
    for (size_t i=0;(i=answer.find("\\n",i))!=std::string::npos;i++) answer.replace(i,2,"\n");
    auto ref=d.encode(answer);
    check(ref.size()>16 && prompt.size()+16<256,"length");
    auto run=[&](pulse::policy m,int n){return run_case(d,prompt,ref,m,n);};
    auto equal=[&](const trace & a,const trace & b){
        check(a.skipped==b.skipped && a.choices==b.choices &&
              std::memcmp(a.logits.data(),b.logits.data(),a.logits.size()*sizeof(float))==0,"oracle mismatch");
    };
    if (verify) {
        auto stock=run(pulse::dense,5);
        auto all=run(pulse::all,5);
        equal(stock,all);
        auto masked=run(pulse::oracle,5);
        auto events=run(pulse::skip,5);
        equal(masked,events);
        check(std::memcmp(stock.logits.data(),events.logits.data(),d.vocab*sizeof(float))==0,"prompt changed");
        std::cout<<"PASS 6 positions, all logits, skipped="<<events.skipped<<" bytes="<<events.bytes<<std::endl;
        return;
    }
    if (k==0) {
        run(pulse::dense,2);
        run(pulse::skip,2);
        std::cout<<"case,pass,first,steps,skipped,bytes,match,nll_dense,nll_events,kl,dense_prompt,events_prompt,dense_decode,events_decode,dense_faults,events_faults\n";
    }
    constexpr int n=16;
    trace previous[2];
    for (int pass=0;pass<2;pass++) {
        int first=(k+pass)%2;
        trace r[2];
        for (int m:{first,1-first}) r[m]=run(m?pulse::skip:pulse::dense,n);
        if (pass) for (int m=0;m<2;m++) equal(previous[m],r[m]);
        check(std::memcmp(r[0].logits.data(),r[1].logits.data(),d.vocab*sizeof(float))==0,"prompt changed");
        double kl=0,loss_a=0,loss_b=0;
        int match=0;
        for (int j=1;j<=n;j++) {
            match+=r[0].choices[j]==r[1].choices[j];
            auto * a=r[0].logits.data()+j*d.vocab;
            auto * b=r[1].logits.data()+j*d.vocab;
            double x=log_z(a,d.vocab),y=log_z(b,d.vocab);
            loss_a+=x-a[ref[j]];
            loss_b+=y-b[ref[j]];
            for (int h=0;h<d.vocab;h++) kl+=std::exp(a[h]-x)*((a[h]-x)-(b[h]-y));
        }
        check(std::isfinite(kl+loss_a+loss_b),"scores");
        std::cout<<std::setprecision(10)<<k<<','<<pass<<','<<first<<','<<n<<','<<r[1].skipped<<','
                 <<r[1].bytes<<','<<match<<','<<loss_a/n<<','<<loss_b/n<<','<<kl/n<<','
                 <<r[0].initial<<','<<r[1].initial<<','<<r[0].decode<<','<<r[1].decode<<','
                 <<r[0].faults<<','<<r[1].faults<<std::endl;
        if (!pass) for (int m=0;m<2;m++) previous[m]=std::move(r[m]);
    }
}
