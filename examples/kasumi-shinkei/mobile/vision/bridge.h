#pragma once
#include <jni.h>
#include <mutex>
#include "trial.h"
namespace {
Session chat;
Trial trial;
void initialize(){
    static once_flag once;
    call_once(once,[]{auto quiet=[](ggml_log_level,const char*,void*){}; llama_log_set(quiet,nullptr); mtmd_log_set(quiet,nullptr); llama_backend_init();});
}
void release_all(){chat.clear();trial.clear();}
string bytes(JNIEnv * env,jbyteArray a) {
    if(!a) return {};
    string s(env->GetArrayLength(a),'\0');
    if(!s.empty()) env->GetByteArrayRegion(a,0,s.size(),reinterpret_cast<jbyte *>(s.data()));
    check(!env->ExceptionCheck(),"Lettura fallita");
    return s;
}
jbyteArray pack(JNIEnv * env,const string & s) {
    auto a=env->NewByteArray(s.size());
    check(a,"Memoria esaurita");
    if(!s.empty()) env->SetByteArrayRegion(a,0,s.size(),reinterpret_cast<const jbyte *>(s.data()));
    check(!env->ExceptionCheck(),"Memoria esaurita");
    return a;
}
}
extern "C" JNIEXPORT void JNICALL Java_it_kasumi_shinkei_Vision_cancel(JNIEnv *,jclass,jboolean stop) {
    interrupted.store(stop);
}
extern "C" JNIEXPORT jbyteArray JNICALL Java_it_kasumi_shinkei_Vision_generate(
    JNIEnv * env,jobject self,jbyteArray home,jbyteArray question,jbyteArray previous,jbyteArray last,
    jbyteArray pixels,jint w,jint h,jboolean events,jint limit,jbyteArray system) try {
    initialize();
    if(pixels)chat.clear();
    string dir=bytes(env,home),rgb=bytes(env,pixels);
    check((!pixels && !w && !h) || (pixels && w>0 && h>0 && w<=1024 && h<=1024 && rgb.size()==size_t(w*h*3)),"Formato immagine errato");
    auto callback=env->GetMethodID(env->GetObjectClass(self),"stream","([BJ)V");
    check(callback,"Interfaccia non disponibile");
    long base=faults();
    auto r=answer((dir+"/q35.bin").c_str(),(dir+"/eye.bin").c_str(),bytes(env,question),
        bytes(env,previous),bytes(env,last),pixels?reinterpret_cast<const unsigned char *>(rgb.data()):nullptr,
        w,h,events ? .12f : -1.f,limit,5,[&](const string & text) {
            auto a=pack(env,text);
            long now=faults();
            env->CallVoidMethod(self,callback,a,jlong(now-base));
            env->DeleteLocalRef(a);
            base=now;
            check(!env->ExceptionCheck(),"Interrotto");
        },pixels?nullptr:&chat,nullptr,events && !pixels,bytes(env,system));
    active();
    return pack(env,r.summary());
} catch(const exception & e) {
    release_all();
    if(!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what());
    return nullptr;
}
// All calls other than cancellation run on the same Java executor.
extern "C" JNIEXPORT void JNICALL Java_it_kasumi_shinkei_Vision_release(JNIEnv *,jclass) {
    release_all();
}
extern "C" JNIEXPORT jlongArray JNICALL Java_it_kasumi_shinkei_Vision_measure(
        JNIEnv * env,jobject self,jbyteArray home,jint phase) try {
    initialize();
    if(!phase)release_all();
    auto tick=env->GetMethodID(env->GetObjectClass(self),"tick","(J)V");
    check(tick,"Interfaccia non disponibile");
    long base=faults();
    auto row=trial.run((bytes(env,home)+"/q35.bin").c_str(),phase,[&](const string &){
        long now=faults();
        env->CallVoidMethod(self,tick,jlong(now-base));
        base=now;
        check(!env->ExceptionCheck(),"Interrotto");
    });
    active();
    const auto & r=row.result;
    jlong metrics[]={jlong(r.first*1e6),jlong(r.elapsed*1e6),row.faults,r.steps,r.skipped,r.layers,row.matches,r.scans,r.vocab_skipped,r.major};
    auto data=env->NewLongArray(10);
    check(data,"Memoria esaurita");
    env->SetLongArrayRegion(data,0,10,metrics);
    return data;
} catch(const exception & e){
    release_all();
    if(!env->ExceptionCheck())env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what());
    return nullptr;
}
