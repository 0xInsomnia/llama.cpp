#pragma once
#include <random>
static void fit_test(){
    constexpr int n=24, width=pulse::rows;
    vector<float> x(n*width),y(n*width);
    mt19937 gen(49);
    normal_distribution<float> dist(0,2);
    ggml_tensor a{},b{},op{};
    op.ne[1]=n;op.data=a.data=x.data();b.data=y.data();
    op.src[0]=&a;op.src[1]=&b;
    pulse::min_fraction=.12f;
    pulse::stage ref{},actual{};
    auto sample=[&](){
        for(auto & v:x)v=dist(gen);
        for(auto & v:y)v=dist(gen);
    };
    sample();
    cout<<"method,iterations,ms"<<endl;
    for(char mode:string("WSFFSSFFSSFFS")){
        pulse::fast_fit=mode=='F';
        auto t=Clock::now();
        constexpr int rounds=31;
        for(int r=0;r<rounds;r++)pulse::calibrate(&op,0,1,&actual);
        check(actual.fitted,"expected active layer");
        cout<<mode<<","<<rounds<<","<<seconds(t)*1000<<endl;
    }
    int diff=0;
    for(int count:{8,9,13,16,23,24})for(int i=0;i<8;i++){
        sample();
        op.ne[1]=count;
        ref.fitted=actual.fitted=0;
        pulse::fast_fit=false;
        pulse::calibrate(&op,0,1,&ref);
        pulse::fast_fit=true;
        pulse::calibrate(&op,0,1,&actual);
        if(actual.fitted!=ref.fitted || memcmp(ref.mean,actual.mean,sizeof(ref.mean)) ||
            (ref.fitted && memcmp(ref.threshold,actual.threshold,sizeof(ref.threshold))))++diff;
    }
    cerr<<"Different fit decisions or active tables: "<<diff<<"/48"<<endl;
}
