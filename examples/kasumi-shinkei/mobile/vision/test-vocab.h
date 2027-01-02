#pragma once
#include "trial.h"
int main(int argc,char **argv)try{
    check(argc==3,"expected GGUF and case id");
    llama_backend_init();
    Session session;
    auto quiet=[](const string &){};
    vector<string> questions{task,"Racconta in 150 parole una gita al lago con un finale sorprendente. Descrivi il paesaggio e le persone.",
        "Spiega in italiano, con esempi di codice Python, come ordinare una lista di stringhe per lunghezza. Scrivi almeno 120 parole."};
    int i=stoi(argv[2]);
    if(i==-1){
        auto mp=llama_model_default_params();
        mp.vocab_only=true;
        session.model.reset(llama_model_load_from_file(argv[1],mp));
        check(bool(session.model),"missing vocabulary");
        auto * v=llama_model_get_vocab(session.model.get());
        lexical::begin(v,true,"Un caffè a Forlì, già pronto! 😊");
        check(lexical::enabled && lexical::full && !lexical::locked,"Italian prompt");
        vector<int> seen(lexical::size);
        for(int j:lexical::keep)seen.at(j)++;
        for(int j:lexical::rest){
            seen.at(j)++;
            check(!llama_vocab_is_control(v,j) && !llama_vocab_is_eog(v,j),"control excluded");
        }
        check(all_of(seen.begin(),seen.end(),[](int count){return count==1;}),"partition");
        int win=lexical::keep.front(),next=lexical::keep.back();
        vector<float> scores(lexical::size,-12.f);
        scores[win]=0.f;
        lexical::observe(scores.data(),win,0);
        check(!lexical::full,"strong lead");
        scores[next]=-.25f;
        lexical::observe(scores.data(),win,1);
        check(lexical::full,"weak lead");
        scores[next]=-8.f;
        lexical::observe(scores.data(),win,7);
        check(lexical::full,"refresh");
        scores[lexical::rest.front()]=-3.f;
        lexical::observe(scores.data(),win,8);
        check(lexical::locked && lexical::full,"foreign candidate");
        scores[lexical::rest.front()]=-10.f;
        lexical::observe(scores.data(),win,9);
        check(lexical::locked && lexical::full,"lock duration");
        for(const string & s:{"Traduci ciao","日本語","Привет","مرحبا","Ελλάδα","한국어"}){
            lexical::begin(v,true,s);
            check(!lexical::enabled && !lexical::locked,"script fallback");
        }
        lexical::begin(v,false,"Ciao");
        check(!lexical::enabled,"disabled");
        cout<<"PASS partition, controls, refresh, lead, lock and script fallback. Kept "<<lexical::keep.size()
            <<" optional "<<lexical::rest.size()<<endl;
        return 0;
    }
    check(i>=0 && i<3,"case id");
    cout<<"prompt,mode,steps,layers,up_skipped,partial,vocab_skipped,matches,seconds,major"<<endl;
    Replay base;
    base.steps=24;
    answer(argv[1],"",questions[i],"","",nullptr,0,0,-1,64,5,quiet,&session,&base);
    vector<llama_token> alt;
    for(char mode:string(i==0?"DVCCVD":i==1?"CDVVDC":"VCDDCV")){
        Replay r;
        r.steps=base.steps;
        r.feed.assign(base.choices.begin(),base.choices.end()-1);
        auto res=answer(argv[1],"",questions[i],"","",nullptr,0,0,mode=='C'?.12f:-1.f,64,5,quiet,&session,&r,mode!='D');
        check(r.choices.front()==base.choices.front(),"prompt mismatch");
        int matches=0;
        for(int j=1;j<=r.steps;j++)matches+=r.choices[j]==base.choices[j];
        cout<<i<<","<<mode<<","<<r.steps<<","<<res.layers<<","<<res.skipped<<","<<res.scans<<","<<res.vocab_skipped<<","<<matches<<","<<res.elapsed<<","<<r.decode_faults<<endl;
        check(mode!='D' || matches==r.steps,"unstable baseline");
        check(mode=='D' || res.scans,"projection not active");
        if(mode=='C'){
            if(alt.empty())alt=r.choices;
            else check(alt==r.choices,"unstable events");
        }
    }
}catch(const exception & e){cerr<<e.what()<<endl;return 1;}
