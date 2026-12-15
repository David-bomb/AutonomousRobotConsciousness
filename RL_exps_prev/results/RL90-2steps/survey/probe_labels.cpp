#include "observable_lookahead.cpp"

extern "C" __declspec(dllexport) int prefix_labels(const char* layouts,int w,int h,const int* points,
        const int* states,int n,int* out){
    array<int,5> sites;copy(points,points+5,sites.begin());
    Lookahead pair(sites[4],0);
    for(int k=0;k<2;k++)pair.worlds.push_back(make_unique<Hypothesis>(
        vector<char>(layouts+k*w*h,layouts+(k+1)*w*h),w,h,sites));
    for(int j=0;j<n;j++){
        const int* s=states+4*j;pair.known_phase=s[3];
        pair.values(s[0],s[1],s[2],out+24*j);
    }
    return 1;
}
