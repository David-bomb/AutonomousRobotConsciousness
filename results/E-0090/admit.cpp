// E90 additions. Use exactly the generator's graph, sibling ordering and canonical paths from E71.
#include "placement.cpp"
namespace {
struct Leg90 {
    int length=0,goal_index=-1;
    array<int,2> first{-1,-1},last{-1,-1},gap{0,0};
};
Leg90 extract90(int src,int target,int goal,const vector<int>& parent,const vector<int>& kind){
    vector<int> path;
    for(int p=target;p!=src;p=parent[p])path.push_back(p);
    reverse(path.begin(),path.end());
    Leg90 s;s.length=int(path.size());
    for(int j=0;j<s.length;++j){
        int p=path[j],i=j+1;
        if(p==goal)s.goal_index=i;
        if(kind[p]==0)continue;
        int k=kind[p]-1;
        if(s.first[k]<0)s.first[k]=i;
        if(s.last[k]>=0)s.gap[k]=max(s.gap[k],i-s.last[k]);
        s.last[k]=i;
    }
    return s;
}
Leg90 join90(Leg90 a,const Leg90& b){
    if(a.goal_index<0 && b.goal_index>=0)a.goal_index=a.length+b.goal_index;
    for(int k=0;k<2;k++){
        a.gap[k]=max(a.gap[k],b.gap[k]);
        if(b.first[k]<0)continue;
        int first=a.length+b.first[k];
        if(a.last[k]>=0)a.gap[k]=max(a.gap[k],first-a.last[k]);
        if(a.first[k]<0)a.first[k]=first;
        a.last[k]=a.length+b.last[k];
    }
    a.length+=b.length;return a;
}
}
extern "C" __declspec(dllexport) int admit90(const uint8_t* grid,int w,int h,const int* sites,const int* types,int m,
         const int* starts,int ns,int cap,double* start_prob,int* flags,int* details){
    Geometry g(grid,w,h);
    vector<int> road,kind(g.n,0);
    for(int x=0;x<w;x++)for(int y=0;y<h;y++)if(grid[y*w+x])road.push_back(y*w+x);
    int N=int(road.size());if(N<2 || ns<1 || m<1)return 0;
    for(int i=1;i<m;i++)kind[sites[i]]=types[i];
    int K=cap<=0?N:min(cap,N);
    fill(start_prob,start_prob+ns,.23/N);
    for(int j=0;j<K;j++){
        int lo=j*N/K,hi=(j+1)*N/K;
        auto d=g.wave(road[lo+(hi-lo)/2]);
        for(int t=0;t<ns;t++){
            int a=starts[t],rank=0;
            if(d[a]<0)return 0;
            for(int p:road)rank+=d[p]<d[a] || (d[p]==d[a] && (p%w<a%w || (p%w==a%w&&p/w<a/w)));
            if(rank>=N/2)start_prob[t]+=.77*(hi-lo)/(double(N)*(N-N/2));
        }
    }
    vector<vector<Leg90>> service(m,vector<Leg90>(m));
    for(int i=1;i<m;i++){
        vector<int> pred;auto dist=g.wave(sites[i],&pred);
        for(int j=0;j<m;j++)if(i!=j && (!j||types[i]!=types[j])){
            if(dist[sites[j]]<0)return 0;
            service[i][j]=extract90(sites[i],sites[j],sites[0],pred,kind);
        }
    }
    for(int t=0;t<ns;t++){
        int s=starts[t];
        vector<int> pred;auto dist=g.wave(s,&pred);
        vector<Leg90> from(m);
        for(int i=0;i<m;i++){
            if(dist[sites[i]]<0)return 0;
            from[i]=extract90(s,sites[i],sites[0],pred,kind);
        }
        int direct=from[0].length;
        for(int i=0;i<m;i++)for(int j=0;j<m;j++){
            int offset=(t*m+i)*m+j;
            if((!i&&j) || (i&&j&&types[i]==types[j])){flags[offset]=128;continue;}
            Leg90 trip=from[i];
            if(i){trip=join90(trip,service[i][j]);if(j)trip=join90(trip,service[j][0]);}
            int problems=(N<=m+2?1:0)|(direct<10?2:0)|(trip.goal_index!=trip.length?4:0);
            int* info=details?details+8*offset:nullptr;
            if(info){info[0]=direct;info[1]=trip.length;}
            for(int k=0;k<2;k++){
                bool needed=types[i]==k+1||types[j]==k+1;
                int period=k+1;
                int first=trip.first[k]<0?trip.length:trip.first[k];
                int lo=((needed?first:trip.length)+period-1)/period;
                int hi=needed?min(100,(direct-1)/period):min(100,lo+4);
                if(lo>hi)problems|=8<<k;
                int worst=trip.gap[k];
                if(trip.last[k]>=0)worst=max(worst,trip.length-trip.last[k]);
                if(worst>100*period-1)problems|=32<<k;
                if(info){info[2+3*k]=lo;info[3+3*k]=hi;info[4+3*k]=worst;}
            }
            flags[offset]=problems;
        }
    }
    return 1;
}
