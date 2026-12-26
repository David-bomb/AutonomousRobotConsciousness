// Materialize the unique (start, time) pairs allowed by the public generator,
// before any service contact; initial fuel and health then follow from time.
#include "origin_witness.cpp"
extern "C" __declspec(dllexport) int prefix_origins(const char* memory,const char* grid,int w,int h,int p,int goal,
            int fuel,int hp,int max_time,int* out,int capacity){
    OriginEvidence e(memory,w,h,p,goal,fuel,hp);
    Board board(grid,w,h);array<vector<int>,5> d;
    for(int j=0;j<5;j++)d[j]=board.dist(e.site[j]);
    const int dims[][2]={{9,13},{11,14},{13,17},{15,18}}, lo[]={28,38,48,58};
    const int m1[][2]={{5,8},{3,6},{2,4},{0,2}}, m2[][2]={{7,12},{5,9},{3,6},{1,4}};
    int n=0;
    for(int a:e.centres){
        if(find(e.site.begin(),e.site.end(),a)!=e.site.end())continue;
        int direct=d[4][a],hy=min(w/2,h/2),hx=max(w/2,h/2);
        vector<char> supported(max_time+1);
        for(int level=0;level<4;level++){
            if(hy<dims[level][0]||hx>dims[level][1]||direct<lo[level]||direct>lo[level]+26)continue;
            for(int i=0;i<4;i++)for(int j=0;j<4;j++){
                if((i<2)==(j<2))continue;
                int first=d[i][a],leg=d[i][e.site[j]],end=d[4][e.site[j]];
                if(first<4||first>min(27,direct/2)||first+d[4][e.site[i]]<direct+2||leg<4||leg>43||end>93||end+leg>99)continue;
                bool extras=true;
                for(int k=0;k<4;k++)if(k!=i&&k!=j&&(d[k][a]<4||d[k][a]+d[4][e.site[k]]<=direct))extras=false;
                if(!extras)continue;
                for(int t=e.earliest[a];t<=max_time;t++){
                    int f0=fuel+t,h0=hp+t/2,small=i<2?f0:h0,big=i<2?h0:f0,x=small-first,y=big-first-leg;
                    if(small<direct&&big<min(100,direct)&&x>=m1[level][0]&&x<=m1[level][1]&&y>=m2[level][0]&&y<=m2[level][1])supported[t]=1;
                }
            }
        }
        for(int t=0;t<=max_time;t++)if(supported[t]){
            if(n>=capacity)return -1;out[2*n]=a;out[2*n+1]=t;n++;
        }
    }
    return n;
}
