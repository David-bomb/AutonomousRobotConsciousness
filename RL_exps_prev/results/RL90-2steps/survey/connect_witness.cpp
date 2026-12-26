#include "twin_trees.cpp"
namespace {
struct Roads {
    vector<int> parent;
    explicit Roads(int n):parent(n){for(int i=0;i<n;i++)parent[i]=i;}
    int root(int p){while(p!=parent[p]){parent[p]=parent[parent[p]];p=parent[p];}return p;}
    bool join(int a,int b){a=root(a);b=root(b);if(a==b)return false;parent[a]=b;return true;}
};
}
extern "C" __declspec(dllexport) int connect_witness(const char* actual,const char* memory,const char* mask,
        int w,int h,int fuel,int health,int next,int limit,const int* anchors,int count,int trials,unsigned seed,
        char* first,char* history,int* stats){
    std::fill(stats,stats+7,0);
    Tree original(actual,w,h),source(mask,w,h);source.marker=original.marker;
    std::string fixed(memory,w*h);
    for(int p:original.marker)fixed[p]=actual[p];
    auto d=source.fields();int pos=anchors[3*(count-1)];
    auto path=[&](int p,int kind){
        int a=2*kind;if(d[a+1][p]<d[a][p])a++;
        if(d[a][p]>=far)return false;
        while(d[a][p]){
            int q=-1;
            for(int delta:source.shift)if(d[a][p+delta]==d[a][p]-1){q=p+delta;break;}
            if(q<0 || fixed[q]=='#')return false;
            if(fixed[q]=='?')fixed[q]='.';
            p=q;
        }
        return true;
    };
    for(int i=std::max(0,count-2);i<count;i++)for(int k=0;k<2;k++)
        if(!path(anchors[i*3],k))return -1;
    if(!path(next,0))return -1;
    Roads required(w*h);vector<int> optional;std::string base(w*h,'#');int needed=0;
    for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
        int p=y*w+x;
        if((x%2)&&(y%2)){if(fixed[p]=='#')return -2;base[p]='.';needed++;continue;}
        if(!(x%2)&&!(y%2)){if(fixed[p]!='?'&&fixed[p]!='#')return -2;continue;}
        if(fixed[p]=='?')optional.push_back(p);
        else if(fixed[p]!='#'){
            int shift=(x%2)?w:1;if(!required.join(p-shift,p+shift))return -3;
            base[p]='.';
        }
    }
    for(int p:original.marker)base[p]=actual[p];
    std::mt19937 gen(seed);
    for(int t=0;t<trials;t++){
        Roads components=required;source.grid=base;
        std::shuffle(optional.begin(),optional.end(),gen);
        for(int p:optional){
            int offset=(p%w)%2?w:1;
            if(components.join(p-offset,p+offset))source.grid[p]='.';
        }
        if(!source.pure())return -4;
        stats[0]++;auto fields=source.fields();
        if(source.reading(fields,next,0)>limit)continue;
        bool current=true,past=true;
        for(int i=0;i<count;i++)for(int k=0;k<2;k++)if(source.reading(fields,anchors[i*3],k)!=anchors[i*3+1+k]){
            past=false;if(i>=count-2)current=false;
        }
        if(!current)continue;stats[1]++;
        if(!source.certificate(fields,fuel,health))continue;
        stats[2]++;
        if(stats[2]==1)std::copy(source.grid.begin(),source.grid.end(),first);
        if(!past)continue;
        stats[3]++;
        if(stats[3]==1)std::copy(source.grid.begin(),source.grid.end(),history);
    }
    return 1;
}
