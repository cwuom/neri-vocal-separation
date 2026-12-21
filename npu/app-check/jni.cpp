// Call runner.cpp's main as a function; output goes to the app's own log file
#include <jni.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
int runner_main(int argc, char ** argv);
static std::string text(JNIEnv * env, jstring s) { const char * c = env->GetStringUTFChars(s, nullptr); std::string r = c; env->ReleaseStringUTFChars(s, c); return r; }
extern "C" JNIEXPORT jint JNICALL Java_dev_nvs_npucheck_Main_run(JNIEnv * env, jclass, jstring dir, jstring log, jobjectArray args) {
    int fd = open(text(env, log).c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    dup2(fd, 1); dup2(fd, 2); setvbuf(stdout, nullptr, _IOLBF, 4096);
    setenv("ADSP_LIBRARY_PATH", text(env, dir).c_str(), 1);
    setenv("GGML_HEXAGON_LIBHTP_DIR", text(env, dir).c_str(), 1);
    std::vector<std::string> v{"runner"};
    for (int i = 0; i < env->GetArrayLength(args); i++) v.push_back(text(env, (jstring) env->GetObjectArrayElement(args, i)));
    std::vector<char *> p; for (auto & s : v) p.push_back(s.data());
    int code = runner_main((int) p.size(), p.data());
    fflush(stdout);
    return code;
}
