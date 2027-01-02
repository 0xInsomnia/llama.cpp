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
    assert(hints("verifica il significato di configurazione").empty());
    assert(!hints("FICA!").empty() && !hints("«pompino»").empty());
    assert(hints("ficato pompinoide").empty());
}
