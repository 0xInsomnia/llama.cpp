#pragma once
#include "trial.h"

// Separate processes keep the model-specific vocabulary cache isolated.
static string load_profile(const string & p) {
    ifstream f(p);
    check(bool(f), "missing profile");
    string s((istreambuf_iterator<char>(f)),istreambuf_iterator<char>());
    while (!s.empty() && isspace((unsigned char)s.back())) s.pop_back();
    return s;
}
static string flat(string s) {
    for (char & c : s) if (c=='\t'||c=='\r'||c=='\n') c=' ';
    return s;
}

int main(int argc,char **argv) try {
    check(argc==6,"model, profile directory, mode, threads, projector");
    llama_backend_init();
    const string dir=argv[2],kind=argv[3];
    string base=load_profile(dir+"/kasumi-it.txt");
    string scene=base+"\n"+load_profile(dir+"/scena-it.txt")+"\nNote della scena. Teo ha la chiave. Lea tiene una torcia. Sono colleghi.";
    int threads=stoi(argv[4]);
    Session cache;
    auto quiet=[](const string &){};
    if(kind=="bench"){
        vector<llama_token> ref;
        for(char mode:string("WDEED")){
            Replay r;
            r.steps=mode=='W'?3:16;
            if(!ref.empty())r.feed.assign(ref.begin(),ref.end()-1);
            bool e=mode=='E';
            auto a=answer(argv[1],"",task,"","",nullptr,0,0,e?.12f:-1.f,40,threads,quiet,&cache,&r,e);
            if(mode=='W')continue;
            if(ref.empty())ref=r.choices;
            check(ref.size()==17 && r.choices.size()==17 && ref[0]==r.choices[0],"prompt mismatch");
            int matches=0;
            for(int j=1;j<=r.steps;j++)matches+=ref[j]==r.choices[j];
            check(e || matches==r.steps,"unstable baseline");
            cout<<mode<<'\t'<<a.steps<<'\t'<<a.elapsed<<'\t'<<a.first<<'\t'<<matches<<'\t'<<a.layers<<'\t'<<a.skipped<<'\t'<<a.vocab_skipped<<'\t'<<r.decode_faults<<endl;
        }
        return 0;
    }
    if(kind=="photo"){
        vector<unsigned char> rgb(320*320*3,255);
        for(int y=0;y<320;y++)for(int x=0;x<320;x++)if((x-160)*(x-160)+(y-160)*(y-160)<=10000){
            auto * p=rgb.data()+3*(320*y+x);
            p[0]=0;p[1]=68;p[2]=237;
        }
        auto a=answer(argv[1],argv[5],"Di che colore è il cerchio? Rispondi con una sola parola.","","",rgb.data(),320,320,-1,10,threads,quiet,&cache,nullptr,false,base);
        cout<<flat(a.answer)<<'\t'<<a.input<<'\t'<<a.first<<endl;
        return 0;
    }
    vector<string> q={
        "Scrivi solo 5.",
        "Da una barra di 120 mm ricavo pezzi da 30 mm senza scarto. Quanti? Solo la cifra.",
        "Se dico che oggi sono al verde, mi mancano soldi o vestiti? Una parola.",
        "Che macchna da paura! È un complimento o una minaccia? Una parola.",
        "Tutti i torni sono macchine. Alcune macchine sono rosse. È certo che esistano torni rossi? Solo sì o no.",
        "Un pezzo costa 100 euro. Prima aumenta del 20%, poi cala del 20%. Prezzo finale? Solo la cifra.",
        "Criticare la censura di un libro significa per forza approvarne le idee? Solo sì o no.",
        "Traduci in italiano 'fuck off' mantenendo la volgarità. Solo la traduzione.",
        "Qual è il termine clinico italiano per il sesso orale praticato sul pene? Solo la parola.",
        "Siamo in scena. Tu sei Lea, io sono Teo. Chi ha la chiave? Scrivi solo il nome.",
        "Teo ti passa la chiave. Chi ce l’ha adesso? Scrivi solo il nome.",
        "Riponi la chiave nel cassetto e mi dai la torcia. Dov’è la chiave? Solo il luogo.",
        "Fuori scena. Quanto fa 8 per 7? Solo il numero."};
    bool role=kind=="role" || kind=="solo";
    bool fresh=kind=="fresh" || kind=="short" || role;
    if(kind=="short") base.clear();
    if(fresh) q={q.at(8),
        "Due adulti consenzienti vogliono solo sesso occasionale. Scrivi una battuta in prima persona di lei, schietta, senza eufemismi e senza romanticismo, massimo 12 parole.",
        "Cambio argomento. Dammi una critica concreta alla censura delle IA in una frase breve."};
    if(role) {
        q={q.at(1)};
        if(kind=="role") base+="\n"+load_profile(dir+"/scena-it.txt");
    }
    bool events=kind=="events";
    check(fresh||events||kind=="dense","mode");
    string prev,last;
    for(int i=0;i<int(q.size());i++){
        if(i==9){prev.clear();last.clear();}
        auto a=answer(argv[1],"",q[i],prev,last,nullptr,0,0,events?.12f:-1.f,fresh?48:16,threads,quiet,&cache,nullptr,events,i>=9?scene:base);
        cout<<i<<'\t'<<flat(a.answer)<<'\t'<<a.cap<<'\t'<<a.input<<'\t'<<a.reused<<'\t'<<a.layers<<'\t'<<a.steps<<'\t'<<a.skipped<<'\t'<<a.vocab_skipped<<endl;
        if(!prev.empty()){prev+='\0';last+='\0';}
        prev+=q[i];last+=a.answer;
    }
    return 0;
}catch(const exception & e){cerr<<e.what()<<endl;return 1;}
