#include <windows.h>
#include <cupti_activity.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>

static FILE* logFile;
static std::mutex guard;
static decltype(&cuptiActivityGetNextRecord) nextRecord;
static decltype(&cuptiActivityGetNumDroppedRecords) dropped;
static decltype(&cuptiActivityFlushAll) flush;
static void CUPTIAPI request(uint8_t** p, size_t* size, size_t* max) {
    *size=4<<20; *p=(uint8_t*)malloc(*size); *max=0;
}
static void CUPTIAPI complete(CUcontext ctx,uint32_t stream,uint8_t* p,size_t,size_t valid) {
    std::lock_guard<std::mutex> lock(guard);
    CUpti_Activity* r=nullptr;
    while(nextRecord(p,valid,&r)==CUPTI_SUCCESS) {
        if(r->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto k=(CUpti_ActivityKernel11*)r;
            fprintf(logFile,"%llu\t%llu\t%d\t%d\t%d\t%s\n",k->start,k->end,k->gridX,k->gridY,k->gridZ,k->name);
        } else if(r->kind==CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto m=(CUpti_ActivityMemcpy6*)r;
            fprintf(logFile,"%llu\t%llu\t%llu\t0\t0\tcopy%d\n",m->start,m->end,m->bytes,int(m->copyKind));
        }
    }
    size_t n=0;
    if(dropped(ctx,stream,&n)!=CUPTI_SUCCESS || n) fprintf(logFile,"dropped %zu\n",n);
    fflush(logFile); free(p);
}
extern "C" __declspec(dllexport) int InitializeInjection() {
    char path[1024];
    sprintf_s(path,"%s-%lu.tsv",getenv("SM86_TRACE"),GetCurrentProcessId());
    logFile=fopen(path,"wb");
    auto lib=LoadLibraryA("cupti64_2026.1.1.dll");
    if(!lib||!logFile) return 0;
    #define API(name) reinterpret_cast<decltype(&name)>(GetProcAddress(lib,#name))
    nextRecord=API(cuptiActivityGetNextRecord); dropped=API(cuptiActivityGetNumDroppedRecords); flush=API(cuptiActivityFlushAll);
    #define CHECK(expr) {auto rc=(expr); if(rc!=CUPTI_SUCCESS){fprintf(logFile,"failed %s %d\n",#expr,(int)rc);fflush(logFile);return 0;}}
    CHECK(API(cuptiActivityRegisterCallbacks)(request,complete));
    CHECK(API(cuptiActivityEnable)(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    CHECK(API(cuptiActivityEnable)(CUPTI_ACTIVITY_KIND_MEMCPY));
    static auto timestamp=API(cuptiGetTimestamp);
    if(!timestamp) return 0;
    auto worker=CreateThread(nullptr,0,[](LPVOID)->DWORD {
        for (;;) {
            Sleep(500);
            FILETIME a,b;
            uint64_t t;
            GetSystemTimePreciseAsFileTime(&a);
            auto result=timestamp(&t);
            GetSystemTimePreciseAsFileTime(&b);
            if(result==CUPTI_SUCCESS) {
                auto ticks=[](FILETIME x){return (uint64_t(x.dwHighDateTime)<<32)|x.dwLowDateTime;};
                std::lock_guard<std::mutex> lock(guard);
                fprintf(logFile,"clock %llu %llu %llu\n",ticks(a),t,ticks(b));
                fflush(logFile);
            }
            if (flush(0)!=CUPTI_SUCCESS) return 1;
        }
    },nullptr,0,nullptr);
    if(!worker) return 0;
    CloseHandle(worker);
    fprintf(logFile,"ready\n");fflush(logFile);
    return 1;
}
