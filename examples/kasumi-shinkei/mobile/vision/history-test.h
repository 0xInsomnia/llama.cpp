#pragma once
static void history_test(const char * path){
    Session cache;
    auto quiet=[](const string & text){check(text.size()<80,"unexpected long answer");};
    string q="Leggi questo elenco. ";
    for(int i=0;i<515;i++)q+=" blu";
    q+=". Il codice è 73. Rispondi solo OK.";
    string follow="Qual era il codice? Solo le cifre.";
    auto first=answer(path,"",q,"","",nullptr,0,0,.12f,12,5,quiet,&cache,nullptr,true);
    auto v=llama_model_get_vocab(cache.model.get());
    Dialogue old(follow,q,first.answer,false);
    llama_token ids[2048];
    old.fit(2048,768,[&](const string & s){return llama_tokenize(v,s.data(),s.size(),ids,2048,false,true);});
    check(!old.used && first.input>512 && !first.cap,"history boundary");
    cout<<"turn,input,reused,kept,reply,first_ms,major"<<endl;
    auto show=[](int n,const Response & r){
        string escaped;
        for(char c:r.answer){if(c=='"')escaped+='"';escaped+=c;}
        cout<<n<<","<<r.input<<","<<r.reused<<","<<r.kept<<",\""<<escaped<<"\","<<r.first*1000<<","<<r.major<<endl;
    };
    show(1,first);
    auto next=answer(path,"",follow,q,first.answer,nullptr,0,0,.12f,768,5,quiet,&cache,nullptr,true);
    show(2,next);
    check(next.reused>512 && next.kept==1 && next.answer=="73","missing long prefix");
    auto fresh=answer(path,"","Scrivi solo 5.","","",nullptr,0,0,.12f,12,5,quiet,&cache,nullptr,true);
    show(3,fresh);
    check(!fresh.reused && !fresh.kept,"stale prefix");
}
