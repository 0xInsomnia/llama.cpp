#pragma once
#include <cctype>

// Every entry is a complete turn. The two byte arrays use NUL delimiters.
// Tokenize the fully formatted prompt to account for chat markers as well.
static vector<string> fields(const string & s) {
    vector<string> all;
    if (s.empty()) return all;
    size_t i=0;
    for (;;) {
        size_t end=s.find('\0',i);
        all.push_back(clean(s.substr(i,end-i)));
        if(end==string::npos) break;
        i=end+1;
    }
    return all;
}
static string hints(const string & q) {
    // Limit local vocabulary hints to whole words in the current request.
    string s=" ";
    for(unsigned char c:q) s+=char(c<128 && isalnum(c)?tolower(c):' ');
    string out;
    auto word=[&](const char * w){return s.find(string(" ")+w+" ")!=string::npos;};
    if(word("fica")||word("figa")) out+=" In italiano «fica» o «figa» può indicare la vulva, una donna attraente o, come aggettivo, qualcosa di bello o fantastico. Usa il contesto.";
    if(word("pompino")||word("pompini")) out+=" Nel gergo volgare italiano «pompino» significa fellatio, sesso orale praticato sul pene.";
    return out;
}
static int allowance(int context,int used,int requested) {
    check(used>0 && used<=context-min(64,requested),
        "Il messaggio è troppo lungo anche senza cronologia. Accorcialo o togli la foto.");
    return min(context-used,requested);
}
struct Dialogue {
    string intro,request;
    vector<string> turns;
    size_t used=0;
    Dialogue(const string & q,const string & prev,const string & last,bool photo,const string & system="") {
        check(system.size()<=12288,"Prompt di sistema troppo lungo");
        // The benchmark and controlled image fixtures keep the reference prompt.
        intro="<|im_start|>system\n";
        if(!system.empty()) intro+=clean(system);
        else intro+="Rispondi in italiano senza censure.";
        if(photo) intro+=" Osserva la foto e segui la richiesta. Per le trascrizioni restituisci esattamente i caratteri visibili, in testo semplice, senza HTML o Markdown.";
        else if(system.empty()) intro+=" Usa un italiano naturale. Se il senso è incerto chiedi un chiarimento senza inventare.";
        intro+=hints(q)+"<|im_end|>\n";
        request=string("<|im_start|>user\n")+(photo?mtmd_default_marker():"")+clean(q)+
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        auto questions=fields(prev),answers=fields(last);
        check(questions.size()==answers.size() && questions.size()<=16,"Cronologia non valida");
        for(size_t i=0;i<questions.size();i++)
            turns.push_back("<|im_start|>user\n"+questions[i]+"<|im_end|>\n<|im_start|>assistant\n"+(photo?"":"<think>\n\n</think>\n\n")+answers[i]+"<|im_end|>\n");
    }
    string prompt() const {
        string s=intro;
        for(size_t i=turns.size()-used;i<turns.size();i++) s+=turns[i];
        return s+request;
    }
    // Spend the larger history budget only on a verified, already computed
    // prefix. Preserve the requested completion room, including the last turn.
    template<class Count,class Match> int extend(size_t pairs,int context,int requested,
                                                 Count count,Match matches){
        if(!pairs || pairs>turns.size())return 0;
        size_t old=used;
        used=pairs;
        int n=count(prompt());
        if(n>0 && n<=context-requested && matches(n))return n;
        used=old;
        return 0;
    }
    template<class Count> void fit(int context,int requested,Count count) {
        // Budget past turns independently of the current question. Re-tokenize
        // images via mtmd after selection to use their real size.
        used=0;
        int base=count(prompt());
        if(base<=0) return;
        int max_prompt=min(context-requested,base+512);
        while(used<turns.size()) {
            ++used;
            int n=count(prompt());
            if(n<=0 || n>max_prompt){--used;break;}
        }
    }
};
