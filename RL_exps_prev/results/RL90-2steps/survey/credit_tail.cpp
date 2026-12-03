// Reuse the exact previous training guide from a physically recorded second-service state.
#include "vector_stage.cpp"

extern "C" __declspec(dllexport) int credit_board(const char* grid,int w,int h,int fuel,int health){
    towns.clear();
    vector_add(grid,w,h,fuel,health);
    return int(towns.size());
}

extern "C" __declspec(dllexport) int credit_suffix(int p,int fuel,int health,int steps,
                                                   unsigned char* actions,int capacity,int* result){
    if(towns.size()!=1 || fuel<=0 || health<=0)return -1;
    Driver r;
    r.start(0);
    r.p=p;r.f=fuel;r.hp=health;r.t=steps;
    r.fuel=true;r.repair=true;
    int status=0,n=0;
    while(!status && n<capacity){
        int a=r.guide();
        if(a<0 || a>=8)return -2;
        actions[n++]=static_cast<unsigned char>(a);
        status=r.step(a);
    }
    if(!status)return -3;
    result[0]=status;result[1]=r.p;result[2]=r.f;result[3]=r.hp;result[4]=r.t;
    return n;
}
