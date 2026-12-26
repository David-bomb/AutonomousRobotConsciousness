// The include path is the archived predecessor's unmodified experiment directory.
#include "topo.cpp"
extern "C" __declspec(dllexport) void original_origin(const char *memory,int w,int h,int now,int old,
                                                        const int *sites,const int *readings,const int *stock,
                                                        double *out){
    Problem example(memory,w,h,now,old,sites,readings,stock);
    out[0]=example.origin.p;out[1]=example.origin.steps;out[2]=example.origin.confidence;
}
