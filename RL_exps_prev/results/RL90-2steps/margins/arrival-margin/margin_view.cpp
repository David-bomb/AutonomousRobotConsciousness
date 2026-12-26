// Runtime features. The only grid supplied to this library is the visible cell memory.
#include <algorithm>
#include <array>
#include <cmath>
#include <queue>
#include <string>
#include <vector>
using namespace std;
constexpr int INF=9999, NF=54;
static const int dx[8]={0,1,0,-1,1,1,-1,-1},dy[8]={-1,0,1,0,-1,1,1,-1};
static string memory;
static int width,height,sites[5];
static vector<array<int,8>> edges,weight;
static vector<int> dist[3][5];
static int cheb(int p,int q){return max(abs(p%width-q%width),abs(p/width-q/width));}
static void prepare(string board,int w,int h){
    if(board==memory&&w==width)return;
    memory=board;width=w;height=h;
    int n=w*h,k=0;
    for(char c:{'F','R','B'})for(int p=0;p<n;p++)if(board[p]==c&&k<5)sites[k++]=p;
    edges.assign(n,{});weight.assign(n,{});
    for(auto &e:edges)e.fill(-1);
    auto road=[&](int x,int y){return x>=0&&x<w&&y>=0&&y<h&&board[y*w+x]!='#';};
    for(int p=0;p<n;p++) if(board[p]!='#')for(int a=0;a<8;a++){
        int x=p%w,y=p/w,xx=x+dx[a],yy=y+dy[a];
        if(!road(xx,yy)||(dx[a]&&dy[a]&&(!road(x,yy)||!road(xx,y))))continue;
        int q=yy*w+xx;edges[p][a]=q;
        bool unknown=board[p]=='?'||board[q]=='?'||(dx[a]&&dy[a]&&(board[y*w+xx]=='?'||board[yy*w+x]=='?'));
        weight[p][a]=unknown?3:2;
    }
    for(int kind=0;kind<3;kind++)for(int j=0;j<5;j++){
        auto &d=dist[kind][j];
        d.assign(n,INF);d[sites[j]]=0;
        if(kind==1){
            using Node=pair<int,int>;priority_queue<Node,vector<Node>,greater<Node>> todo;todo.push({0,sites[j]});
            while(!todo.empty()){
                auto [v,p]=todo.top();todo.pop();if(v!=d[p])continue;
                for(int a=0;a<8;a++){
                    int q=edges[p][a],cost=weight[p][a];
                    if(q>=0&&d[q]>v+cost){d[q]=v+cost;todo.push({d[q],q});}
                }
            }
        }else{
            queue<int> todo;todo.push(sites[j]);
            while(!todo.empty()){
                int p=todo.front();todo.pop();
                for(int a=0;a<8;a++){
                    int q=edges[p][a];
                    if(q>=0&&d[q]==INF&&(kind==0||weight[p][a]==2)){d[q]=d[p]+1;todo.push(q);}
                }
            }
        }
    }
}
static float clipped(float x){return max(-4.f,min(4.f,x));}

extern "C" __declspec(dllexport) int observe(const char* board,int w,int h,int pos,int fuel,int hp,int df,int dr,
           int last,int moved,int oldf,int oldr,float *out,unsigned char *mask){
    prepare(string(board,w*h),w,h);
    auto D=[&](int t,int j,int p){return min(120.f,float(dist[t][j][p])/(t==1?2.f:1.f));};
    int prev=(last>=0&&moved)?pos-dx[last]-w*dy[last]:pos;
    int unknown=0,legal=0;
    for(int q:edges[pos])legal+=q>=0;
    for(int yy=max(0,pos/w-3);yy<min(h,pos/w+4);yy++)for(int xx=max(0,pos%w-3);xx<min(w,pos%w+4);xx++)
        unknown+=memory[yy*w+xx]=='?';
    int sensors[]={df,dr};
    for(int a=0;a<8;a++){
        int q=edges[pos][a];mask[a]=q>=0;
        for(int j=0;j<5;j++){
            float *v=out+(a*5+j)*NF;int k=0;
            auto put=[&](float z){v[k++]=clipped(z);};
            if(q<0){fill(v,v+NF,0.f);continue;}
            int g=j==4?2:j/2,other=g==0?1:0;
            int stock=g==1?2*hp-1:fuel,opstock=g==1?fuel:2*hp-1;
            int ds=g==2?int(D(0,j,pos)):sensors[g],od=g==2?min(df,dr):sensors[other];
            float op=D(0,j,pos),model=D(1,j,pos),known=D(2,j,pos);
            float tail=min({D(0,other*2,sites[j]),D(0,other*2+1,sites[j]),D(0,4,sites[j])});
            float weightedTail=min({D(1,other*2,sites[j]),D(1,other*2+1,sites[j]),D(1,4,sites[j])});
            float rival=g<2?D(0,j^1,pos):0;
            put(g==0);put(g==1);put(g==2);put(fuel/50.f);put((2*hp-1)/50.f);
            put(df/35.f);put(dr/35.f);put((fuel-df)/15.f);put((2*hp-1-dr)/15.f);
            put((oldf<0?0:oldf-df));put((oldr<0?0:oldr-dr));put(oldf>=0);put(last==a);
            put(last>=0&&dx[a]==-dx[last]&&dy[a]==-dy[last]);put(dx[a]&&dy[a]);put(legal/8.f);
            put(unknown/30.f);put(cheb(pos,sites[j])/30.f);put(cheb(pos,sites[j])-cheb(q,sites[j]));
            for(int t=0;t<3;t++){
                put(D(t,j,pos)/35.f);put(D(t,j,pos)-D(t,j,q));put(D(t,j,prev)-D(t,j,pos));
            }
            put((op-ds)/8.f);put((model-ds)/8.f);put((known-ds)/10.f);put((rival-op)/10.f);
            put((stock-max<float>(ds,op))/15.f);put((opstock-max<float>(ds,op))/15.f);
            put(tail/35.f);put(weightedTail/35.f);put((opstock-max<float>(ds,op)-tail)/12.f);
            put((opstock-max<float>(ds,model)-weightedTail)/12.f);put((opstock-2*ds-od)/25.f);
            put(D(0,4,sites[j])/45.f);put(D(1,4,sites[j])/45.f);put(D(0,4,pos)-D(0,4,q));
            for(int s=0;s<2;s++){
                float nearest=min(D(0,s*2,pos),D(0,s*2+1,pos));
                float next=min(D(0,s*2,q),D(0,s*2+1,q));
                put(nearest-next);put((sensors[s]-nearest)/10.f);
            }
            put(dx[a]*(sites[j]%w-pos%w)/22.f);put(dy[a]*(sites[j]/w-pos/w)/22.f);
            int forward=0,blocked=0,unseen=0;
            for(int b=0;b<8;b++){
                int t=edges[q][b];if(t<0)blocked++;else{
                    forward+=D(0,j,q)>D(0,j,t);unseen+=memory[t]=='?';
                }
            }
            put(forward/4.f);put(blocked/6.f);put(unseen/8.f);
            put(known<120&&known==op);put(g<2&&known<=ds);put(q==sites[j]);
            if(k!=NF)return k;
        }
    }
    return NF;
}
