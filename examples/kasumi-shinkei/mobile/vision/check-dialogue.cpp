// No model required. Use byte counts to force deterministic fit boundaries.
#include <cstddef>
#include <cctype>
#include <string>
#include <stdexcept>
#include <vector>
#include <cassert>
using namespace std;
static void check(bool ok,const char * s){if(!ok)throw runtime_error(s);}
static const char * mtmd_default_marker(){return "<__media__>";}
static string clean(string s){return s;}
#include "dialogue.h"
int main(){
    auto count=[](const string & s){return int(s.size());};
    Dialogue custom("current","","",false,"Scrivi in italiano.");
    assert(custom.intro=="<|im_start|>system\nScrivi in italiano.<|im_end|>\n");
    Dialogue customPhoto("leggi","","",true,"Sii precisa.");
    assert(customPhoto.intro.find("Sii precisa.")!=string::npos && customPhoto.intro.find("trascrizioni")!=string::npos);
    Dialogue word("Cosa significa fica?","","",false,"Test");
    assert(word.intro.find("vulva")!=string::npos);
    Dialogue d("current",string("older\0recent",12),string("old\0new",7),false);
    d.fit(2048,768,count);
    assert(d.used==2 && d.prompt().find("older")<d.prompt().find("recent"));
    d.fit(count(d.prompt())+767,768,count);
    assert(d.used==1 && d.prompt().find("older")==string::npos);
    d.fit(count(d.prompt())+767,768,count);
    assert(!d.used && d.prompt().find("current")!=string::npos);
    assert(allowance(2048,1280,768)==768);
    assert(allowance(2048,1300,768)==748);
    assert(allowance(2048,1984,768)==64);
    try{allowance(2048,1985,768);assert(false);}catch(const runtime_error &){}
    Dialogue v("foto","old",string(1500,'a'),true);
    v.fit(2048,768,count);
    assert(!v.used && v.prompt().find(mtmd_default_marker())!=string::npos);
    Dialogue longChat("next",string(680,'x'),"OK",false);
    longChat.fit(2048,768,count);
    assert(longChat.used==0);
    auto yes=[](int){return true;};
    auto no=[](int){return false;};
    assert(!longChat.extend(2,2048,768,count,yes));
    assert(!longChat.extend(1,2048,768,count,no) && !longChat.used);
    int n=longChat.extend(1,2048,768,count,yes);
    assert(n>512 && longChat.used==1);
    longChat.used=0;
    assert(!longChat.extend(1,n+767,768,count,yes) && !longChat.used);
    assert(longChat.extend(1,n+768,768,count,yes)==n);
    assert(hints("verifica il significato di configurazione").empty());
    assert(!hints("FICA!").empty() && !hints("«pompino»").empty());
    assert(hints("ficato pompinoide").empty());
}
