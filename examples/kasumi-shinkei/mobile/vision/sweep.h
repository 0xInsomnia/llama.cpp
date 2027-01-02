#pragma once
#include "trial.h"
int main(int argc,char **argv)try{
    check(argc==2,"expected GGUF path");
    llama_backend_init();
    Session session;
    auto quiet=[](const string &){};
    vector<string> questions{task,"Racconta in 150 parole una gita al lago con un finale sorprendente. Descrivi il paesaggio e le persone.",
        "Spiega in italiano, con esempi di codice Python, come ordinare una lista di stringhe per lunghezza. Scrivi almeno 120 parole."};
    cout<<"prompt,risk,steps,layers,skipped,bytes_saved,matches,seconds,major"<<endl;
    for(int i=0;i<3;i++){
        Replay base;
        base.steps=32;
        answer(argv[1],"",questions[i],"","",nullptr,0,0,-1,64,5,quiet,&session,&base);
        vector<int> levels={0,35,60,90,120,0};
        rotate(levels.begin()+1,levels.begin()+1+i,levels.end()-1);
        for(int level:levels){
            Replay r;
            r.steps=base.steps;
            r.feed.assign(base.choices.begin(),base.choices.end()-1);
            pulse::risk=level*.001f;
            auto res=answer(argv[1],"",questions[i],"","",nullptr,0,0,level?.12f:-1.f,64,5,quiet,&session,&r);
            check(r.choices.front()==base.choices.front(),"prompt mismatch");
            int matches=0;
            for(int j=1;j<=r.steps;j++)matches+=r.choices[j]==base.choices[j];
            check(level || matches==r.steps,"unstable baseline");
            cout<<i<<","<<level<<","<<r.steps<<","<<res.layers<<","<<res.skipped<<","<<pulse::avoided(true)<<","<<matches<<","<<res.elapsed<<","<<r.decode_faults<<endl;
        }
    }
}catch(const exception & e){cerr<<e.what()<<endl;return 1;}
