#include "paths.cpp"
#include "station_capacity.h"

extern "C" __declspec(dllexport) int station_capacity(const char* grid,int w,int h,const int* sites,
        const int* query,int count,int capacity,unsigned char* out){
    Board b(grid,w,h);
    array<int,5> marked;copy(sites,sites+5,marked.begin());
    for(int mode=0;mode<2;mode++){
        ServiceCapacity solver(b,marked,mode!=0,capacity);
        for(int i=0;i<count;i++){
            const int* s=query+i*4;auto dest=out+(i*2+mode)*9;
            dest[0]=solver.feasible(s[0],s[1],s[2],s[3]);
            for(int a=0;a<8;a++)dest[a+1]=solver.after(s[0],a,s[1],s[2],s[3]);
        }
    }
    return 1;
}
