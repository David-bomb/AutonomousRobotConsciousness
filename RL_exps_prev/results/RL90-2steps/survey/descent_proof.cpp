// Bound next sensor readings using the fixed, certainly open part of the maze.
// Every anchor with reading d imposes d(v) >= d - known_distance(anchor,v).
#include "range_proof.cpp"

namespace {
using Bits=uint64_t;
constexpr int all_signs=3;
struct Signs {
    int w,h,pos,prev,goal,fd,rd,pf,pr,legal,depth_limit,nodes=0;
    string initial;
    vector<array<int,8>> known;
    vector<int> origin;
    vector<vector<int>> paths;
    vector<array<int,8>> graph(const string& map,bool optimistic)const{
        vector<array<int,8>> edges(w*h);
        auto open=[&](int p){return map[p]!='#' && (optimistic||map[p]!='?'||p==goal);};
        for(int p=0;p<w*h;p++){
            edges[p].fill(-1);
            const int x=p%w,y=p/w;
            if(!open(p)||!x||!y||x==w-1||y==h-1)continue;
            for(int a=0;a<8;a++){
                int X=x+dx[a],Y=y+dy[a],q=Y*w+X;
                if(X>0&&Y>0&&X<w-1&&Y<h-1&&open(q)&&open(y*w+X)&&open(Y*w+x))
                    edges[p][a]=q;
            }
        }
        return edges;
    }
    void init(){
        known=graph(initial,false);
        origin={pos,prev};
        for(int a=0;a<8;a++)origin.push_back(known[pos][a]);
        for(int p:origin){
            vector<int> d(w*h,INF),queue;
            if(p>=0){queue.push_back(p);d[p]=0;}
            for(size_t i=0;i<queue.size();i++)
                for(int q:known[queue[i]])if(q>=0&&d[q]==INF){d[q]=d[queue[i]]+1;queue.push_back(q);}
            paths.push_back(move(d));
        }
    }
    // For an actual shortest path starting at origin s the remaining distance at
    // depth t equals reading[s]-t. No path blocked by these lower bounds can be it.
    bool possible(const vector<array<int,8>>& edges,int a,int k,int next_read)const{
        int reads[3]={k?rd:fd,k?pr:pf,next_read};
        int ids[3]={0,1,2+a};
        if(next_read<0)return false;
        for(int i=0;i<3;i++)
            for(int j=i+1;j<3;j++)if(origin[ids[i]]>=0&&origin[ids[j]]>=0&&reads[i]>=0&&reads[j]>=0)
                if(abs(reads[i]-reads[j])>paths[ids[i]][origin[ids[j]]])return false;
        vector<int> lower(w*h,0);
        char site=k?'R':'F';
        for(int p=0;p<w*h;p++){
            for(int j=0;j<3;j++)if(reads[j]>=0)
                lower[p]=max(lower[p],reads[j]-paths[ids[j]][p]);
            if(initial[p]==site && lower[p]>0)return false;
        }
        for(int j=0;j<3;j++){
            int start=origin[ids[j]],limit=reads[j];
            if(start<0||limit<0)continue;
            vector<int> d(w*h,-1),q{start};
            d[start]=0;
            bool found=false;
            for(size_t i=0;i<q.size()&&!found;i++){
                int p=q[i];
                if(initial[p]==site){found=true;break;}
                int t=d[p]+1;
                if(t>limit)continue;
                for(int n:edges[p])if(n>=0&&d[n]<0&&lower[n]<=limit-t){
                    d[n]=t;q.push_back(n);
                }
            }
            if(!found)return false;
        }
        return true;
    }
    Bits solve(string& map,int depth,Bits wanted){
        if(!wanted)return 0;
        if(nodes>=14)return wanted;
        nodes++;
        RangeProof context{w,h,pos,prev,goal,100,100,{fd,rd,pf,pr},1,1,3};
        vector<int> cut;
        if(!context.find_cut(map,cut))return 0;
        auto edges=graph(map,true);
        Bits left=0;
        for(int a=0;a<8;a++)if(legal&(1<<a))for(int k=0;k<2;k++)for(int sign=0;sign<all_signs;sign++){
            Bits bit=Bits(1)<<(6*a+3*k+sign);
            if((wanted&bit)&&possible(edges,a,k,(k?rd:fd)+sign-1))left|=bit;
        }
        if(!left||depth>=depth_limit||cut.empty()||cut.size()>3)return left;
        Bits result=0;
        for(int cell:cut){
            map[cell]='#';
            result|=solve(map,depth+1,left&~result);
            map[cell]='?';
            if(result==left)break;
        }
        return result;
    }
};
}

extern "C" __declspec(dllexport) void descent_proof(const char* memory,int w,int h,int pos,int prev,int goal,
    int fd,int rd,int pf,int pr,int legal,int depth,int* result){
    Signs s{w,h,pos,prev,goal,fd,rd,pf,pr,legal,depth,0,string(memory)};
    s.init();
    string map(memory);
    Bits all=(Bits(1)<<48)-1;
    Bits possible=s.solve(map,0,all);
    for(int a=0;a<8;a++)for(int k=0;k<2;k++)result[2*a+k]=int((possible>>(6*a+3*k))&7);
    result[16]=s.nodes;
}
