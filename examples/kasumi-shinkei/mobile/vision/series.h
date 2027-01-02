#pragma once
#include "trial.h"
int main(int argc,char ** argv) try {
    check(argc==3,"expected model and mode");
    llama_backend_init();
    Session cache;
    string mode=argv[2];
    auto quiet=[](const string &){};
    if(mode=="bench" || mode=="reverse"){
        bool reverse=mode=="reverse";
        string request=reverse?"Racconta in 150 parole una gita al lago con un finale sorprendente. Descrivi il paesaggio e le persone.":task;
        Replay baseline;
        baseline.steps=reverse?48:8;
        answer(argv[1],"",request,"","",nullptr,0,0,-1,64,5,quiet,&cache,&baseline);
        vector<llama_token> ref,alt;
        if(reverse)ref=baseline.choices;
        int64_t skipped=-1;
        cout<<"mode,steps,selected_layers,rows_skipped,match,first_s,decode_s,major_decode"<<endl;
        for(char name:string(reverse?"BDSSDB":"DSBBSD")){
            Replay r;
            r.steps=48;
            if(!ref.empty())r.feed.assign(ref.begin(),ref.end()-1);
            pulse::balance=name=='B';
            auto result=answer(argv[1],"",request,"","",nullptr,0,0,name=='D'?-1.f:.12f,64,5,quiet,&cache,&r);
            if(ref.empty())ref=r.choices;
            else check(r.choices.front()==ref.front(),"prompt mismatch");
            if(name!='D'){
                if(alt.empty()){alt=r.choices;skipped=result.skipped;}
                else check(skipped==result.skipped && alt==r.choices,"scheduling changed decisions");
            }
            int match=0;
            for(int i=1;i<=r.steps;i++) match+=r.choices[i]==ref[i];
            cout<<name<<","<<r.steps<<","<<result.layers<<","<<result.skipped<<","<<match<<","<<result.first<<","<<result.elapsed<<","<<r.decode_faults<<endl;
        }
    } else {
        vector<string> questions={"Il codice è 73. Rispondi solo OK.","Scrivi solo il numero 5.","Quanto fa 3+4? Solo il numero.","Scrivi solamente il colore del cielo sereno.","Qual era il codice iniziale? Solo le cifre.","Quanto fa 8+9? Solo il numero."};
        string prev,last;
        float rate=mode=="dense"?-1.f:.12f;
        cout<<"turn,kind,answer,input,reused,first_s,faults"<<endl;
        for(int i=0;i<int(questions.size());i++){
            auto run=[&](Session * state,const char * kind){
                auto r=answer(argv[1],"",questions[i],prev,last,nullptr,0,0,rate,32,5,quiet,state);
                cout<<i+1<<","<<kind<<","<<r.answer<<","<<r.input<<","<<r.reused<<","<<r.first<<","<<r.major<<endl;
                return r;
            };
            Response a,b;
            if(i%2==0){a=run(&cache,"reuse");b=run(nullptr,"cold");}
            else {b=run(nullptr,"cold");a=run(&cache,"reuse");}
            check(a.answer==b.answer && !a.cap && !b.cap,"different replies");
            if(i) {prev+='\0';last+='\0';}
            prev+=questions[i];last+=a.answer;
        }
        auto fresh=answer(argv[1],"","Scrivi solo la cifra 9.","","",nullptr,0,0,rate,12,5,quiet,&cache);
        check(!fresh.reused && fresh.answer=="9","unexpected prefix");
        interrupted=true;
        try {
            answer(argv[1],"","test","","",nullptr,0,0,rate,12,5,quiet,&cache);
            throw runtime_error("stop missed");
        } catch(const runtime_error & x){check(string(x.what())=="Interrotto","stop mismatch");}
        interrupted=false;
        cache.clear();
        check(!cache.context && !cache.model && cache.ids.empty(),"release failed");
    }
} catch(const exception & e){cerr<<e.what()<<endl;return 1;}
