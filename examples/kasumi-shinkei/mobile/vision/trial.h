#pragma once
static const char * task="Scrivi un testo di 150 parole in italiano sul funzionamento di una fresatrice CNC. Includi un esempio, i vantaggi e i limiti.";
// The first dense run produces the reference chain. Every subsequent
// decode receives those same IDs, even if its own predictions differ.
struct Trial {
    Session engine;
    vector<llama_token> ref;
    int next=0;
    void clear(){engine.clear();ref.clear();next=0;}
    struct Row {
        Response result;
        long faults;
        int matches;
    };
    Row run(const char * model,int phase,function<void(const string &)> emit) {
        if(!phase)clear();
        check(phase>=0 && phase<=4 && phase==next,"Sequenza della prova interrotta");
        bool events=phase==2||phase==3;
        Replay r;
        r.steps=phase?32:6;
        if(phase>=2)r.feed.assign(ref.begin(),ref.end()-1);
        auto result=answer(model,"",task,"","",nullptr,0,0,events?.12f:-1.f,64,5,emit,&engine,&r,events);
        if(phase==1)ref=r.choices;
        int matches=0;
        if(phase){
            check(ref.size()==r.choices.size() && ref[0]==r.choices[0],"Scelta iniziale diversa");
            for(int i=1;i<=r.steps;i++)matches+=ref[i]==r.choices[i];
        }
        check(!events || result.layers>0,"Nessun livello attivo");
        ++next;
        if(phase==4)clear();
        return {result,r.decode_faults,matches};
    }
};
