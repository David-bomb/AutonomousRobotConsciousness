// The option sees only adjacent legal moves. No native environment enters this evaluator.
#include "world.hpp"
namespace {
const int compass[8]={0,2,4,6,1,3,5,7};
int steer(const World& world,int position,int previous,int intent){
    int best=intent,rank=10000;
    for(int a=0;a<8;++a){
        int next=world.edge[position][a];
        if(next<0)continue;
        int arc=abs(compass[intent]-compass[a]);
        int cost=(next==previous?100:0)+10*min(arc,8-arc);
        if(cost<rank){rank=cost;best=a;}
    }
    return best;
}
struct Track{
    State state;
    int previous=-1,commands=0,bumps=0,last=-1,success=0;
    uint32_t path=0;
};
void advance(const World& world,Track& t,int intent,bool literal){
    if(t.state.term)return;
    const int p=t.state.p;
    int a=literal?intent:steer(world,p,t.previous,intent);
    int q=world.edge[p][a];
    t.path|=uint32_t(a+1)<<(4*t.commands);
    ++t.commands;
    t.last=a;t.success=(q>=0);t.bumps+=!t.success;
    t.previous=t.success?p:-1;
    t.state=world.step(t.state,a);
}
}
extern "C" __declspec(dllexport) void options82(const uint8_t* boards,const uint8_t* kinds,int nw,int w,int h,
        int pos,int goal,const int* reserves,int nr,int pre,int post,float* values,int* keys,uint32_t* paths){
    for(int k=0;k<nw;k++){
        World g(w,h,goal,boards+k*w*h,kinds);
        for(int a=0;a<8;a++){
            Track shadow{{pos,100,100,0}};
            for(int j=0;j<pre;j++)advance(g,shadow,a,j==0);
            int* key=keys+(k*8+a)*6;
            key[0]=shadow.state.p;
            g.obs(shadow.state.p,key+1);
            key[4]=shadow.last;key[5]=shadow.success;
            for(int t=0;t<nr;t++){
                Track prefix{{pos,reserves[t*3],reserves[t*3+1],reserves[t*3+2]}};
                for(int j=0;j<pre;j++)advance(g,prefix,a,j==0);
                for(int b=0;b<8;b++){
                    auto x=prefix;
                    for(int j=0;j<post;j++)advance(g,x,b,false);
                    const int idx=((k*nr+t)*8+a)*8+b;
                    values[idx]=g.value(x.state)-.01f*x.commands-.25f*x.bumps;
                    paths[idx]=x.path;
                }
            }
        }
    }
}
