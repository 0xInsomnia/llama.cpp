#pragma once
#include <jni.h>
#include <mutex>
namespace {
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
    jbyteArray pixels,jint w,jint h,jboolean events,jint limit) try {
    static once_flag once;
    call_once(once,[]{auto quiet=[](ggml_log_level,const char*,void*){}; llama_log_set(quiet,nullptr); mtmd_log_set(quiet,nullptr); llama_backend_init();});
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
        });
    active();
    return pack(env,r.summary());
} catch(const exception & e) {
    if(!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what());
    return nullptr;
}
