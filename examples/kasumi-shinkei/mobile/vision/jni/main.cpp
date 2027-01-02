#include "jni.h"
#include <cassert>
extern "C" JNIEXPORT jbyteArray JNICALL Java_it_kasumi_shinkei_Vision_generate(JNIEnv*,jobject,jbyteArray,jbyteArray,jbyteArray,jbyteArray,jbyteArray,jint,jint,jboolean,jint,jbyteArray);
extern "C" JNIEXPORT void JNICALL Java_it_kasumi_shinkei_Vision_cancel(JNIEnv*,jclass,jboolean);
extern "C" JNIEXPORT void JNICALL Java_it_kasumi_shinkei_Vision_release(JNIEnv*,jclass);
extern "C" JNIEXPORT jlongArray JNICALL Java_it_kasumi_shinkei_Vision_measure(JNIEnv*,jobject,jbyteArray,jint);
int main(){
    JavaVM *vm=nullptr;
    JNIEnv *env=nullptr;
    JavaVMOption opts[2]={{(char*)"-Djava.class.path=jit/classes",nullptr},{(char*)"-Xcheck:jni",nullptr}};
    JavaVMInitArgs args{JNI_VERSION_1_6,2,opts,JNI_FALSE};
    assert(JNI_CreateJavaVM(&vm,&env,&args)==JNI_OK);
    jclass c=env->FindClass("it/kasumi/shinkei/Vision");assert(c);
    JNINativeMethod methods[4]={{(char*)"generate",(char*)"([B[B[B[B[BIIZI[B)[B",(void*)&Java_it_kasumi_shinkei_Vision_generate},
        {(char*)"cancel",(char*)"(Z)V",(void*)&Java_it_kasumi_shinkei_Vision_cancel},
        {(char*)"release",(char*)"()V",(void*)&Java_it_kasumi_shinkei_Vision_release},
        {(char*)"measure",(char*)"([BI)[J",(void*)&Java_it_kasumi_shinkei_Vision_measure}};
    assert(!env->RegisterNatives(c,methods,4));
    jmethodID m=env->GetStaticMethodID(c,"main","([Ljava/lang/String;)V");assert(m);
    env->CallStaticVoidMethod(c,m,nullptr);
    auto fail=env->ExceptionCheck();if(fail)env->ExceptionDescribe();
    vm->DestroyJavaVM();
    return fail;
}
