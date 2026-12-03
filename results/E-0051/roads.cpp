// Unit-length graph with the native diagonal corner rule. FIFO propagates all tied first moves.
#include <cstdint>
#include <vector>
#include <algorithm>
extern "C" __declspec(dllexport) void query(const uint8_t* maps, const int* kind,
    int h, int w, int k, int start, int target, int goal, int* distances, uint8_t* actions) {
    const int dx[8]={0,1,0,-1,1,1,-1,-1}, dy[8]={-1,0,1,0,-1,1,1,-1};
    const int n=w*h;
    std::vector<int> queue(n), dist(n);
    std::vector<uint8_t> first(n);
    for(int sample=0;sample<k;sample++) {
        const auto* road=maps+sample*n;
        std::fill(dist.begin(),dist.end(),-1);
        std::fill(first.begin(),first.end(),0);
        dist[start]=0; queue[0]=start;
        int filled=1;
        for(int i=0;i<filled;i++) {
            int p=queue[i],x=p%w,y=p/w;
            for(int a=0;a<8;a++){
                int nx=x+dx[a],ny=y+dy[a];
                if(nx<0 || nx>=w || ny<0 || ny>=h) continue;
                int q=ny*w+nx;
                if(!road[q] || !road[y*w+nx] || !road[ny*w+x]) continue;
                if(dist[q]==-1){dist[q]=dist[p]+1; queue[filled++]=q;}
                if(dist[q]==dist[p]+1) first[q]|=(p==start ? 1<<a : first[p]);
            }
        }
        int* out=distances+sample*4; auto* bits=actions+sample*4;
        std::fill(out,out+4,-1); std::fill(bits,bits+4,0);
        out[0]=dist[goal];bits[0]=first[goal];out[3]=dist[target];bits[3]=first[target];
        for(int i=0;i<filled;i++){
            int p=queue[i],g=kind[p];
            if(g==0) continue;
            if(out[g]<0) out[g]=dist[p];
            if(dist[p]==out[g]) bits[g]|=first[p];
        }
    }
}
