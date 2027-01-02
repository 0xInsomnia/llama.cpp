#pragma once
#include "trial.h"
#include "history-test.h"
#include "fit-test.h"
int main(int argc,char **argv)try{
    check(argc>=2,"expected model");
    if(string(argv[1])=="fit"){fit_test();return 0;}
    llama_backend_init();
    if(argc==3 && string(argv[2])=="history"){history_test(argv[1]);return 0;}
    Session cache;
    auto quiet=[](const string &){};
    cout<<"mode,input,first_ms,layers,skipped,choices,faults"<<endl;
    vector<llama_token> ref;
    int64_t skipped=-1;
    for(char mode:string("WSFFS")){
        Replay r;
        r.steps=4;
        pulse::fast_fit=mode=='F';
        const auto result=answer(argv[1],"",task,"","",nullptr,0,0,.12f,16,5,quiet,&cache,&r,true);
        cout<<mode<<","<<result.input<<","<<result.first*1000<<","<<result.layers<<","<<result.skipped<<",";
        for(auto id:r.choices)cout<<id<<"_";
        cout<<","<<result.major<<endl;
        if(ref.empty()){ref=r.choices;skipped=result.skipped;}
        check(ref==r.choices && skipped==result.skipped && skipped>0,"decisions changed");
    }
}catch(const exception & e){cerr<<e.what()<<endl;return 1;}
