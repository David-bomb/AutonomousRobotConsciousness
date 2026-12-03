// Train five explicit destinations rather than collapsing two fuel or two repair sites into one gauge.
#include "goal_data.cpp"
namespace {
struct SitesWorld{
    int w,h,start;array<int,5> site;
    vector<array<int,8>> edge;
    array<vector<int>,5> d;array<vector<double>,5> forks;
    array<array<int,4>,3> required;
    SitesWorld(const char* g,int W,int H):w(W),h(H),edge(w*h){
        int f=0,r=2;
        for(int p=0;p<w*h;++p){edge[p].fill(-1);char c=g[p];if(c=='#')continue;
            if(c=='A')start=p;if(c=='F')site[f++]=p;if(c=='R')site[r++]=p;if(c=='B')site[4]=p;
            for(int a=0;a<8;++a){int v=p+dx[a]+w*dy[a];if(g[v]!='#'&&g[p+dx[a]]!='#'&&g[p+w*dy[a]]!='#')edge[p][a]=v;}
        }
        for(int k=0;k<5;++k){d[k].assign(w*h,20000);forks[k].assign(w*h,0.);vector<int> queue{site[k]};d[k][site[k]]=0;
            for(size_t j=0;j<queue.size();++j){int u=queue[j];
                for(int v:edge[u])if(v>=0&&d[k][v]>d[k][u]+1){d[k][v]=d[k][u]+1;queue.push_back(v);}}
            for(int u:queue)if(d[k][u]){int good=0,degree=0,tempt=0;double across=1.e6;
                auto taxi=[&](int v){return abs(v%w-site[k]%w)+abs(v/w-site[k]/w);};
                for(int v:edge[u])if(v>=0){++degree;
                    if(d[k][v]<d[k][u]){++good;across=min(across,forks[k][v]);}else tempt+=taxi(v)<=taxi(u);}
                int wrong=max(0,degree-good-1);
                forks[k][u]=across+min(2.,(.5*wrong+.35*min(tempt,wrong))/max(1,good));
            }
        }
        for(int z=0;z<3;++z){auto& need=required[z];need.fill(20000);
            for(int i=0;i<4;++i)if(cost(4,site[i],z)<=(i<2?100:199))need[i]=cost(4,site[i],z);
            // A reachable pair is a valid replenishment option; direct exit remains an explicit alternative.
            for(int i=0;i<4;++i)for(int j=0;j<4;++j)if((i<2)!=(j<2)&&cost(j,site[i],z)+cost(i,site[j],z)<=100)
                need[i]=min(need[i],1+cost(j,site[i],z));
            for(int rep=0;rep<5;++rep)for(int i=0;i<4;++i)for(int j=0;j<4;++j)if(i!=j){
                int leg=cost(j,site[i],z),cap=i<2?100:199;
                if(leg>cap)continue;
                if((i<2)==(j<2))need[i]=min(need[i],leg+need[j]);
                else if(cap-leg>=need[j])need[i]=min(need[i],leg+1);
            }
        }
    }
    int cost(int k,int p,int z)const{return d[k][p]+int(round((z==0?0.:z==1?1.:2.5)*forks[k][p]));}
    int margin(int k,int p,int fuel,int hp,int z)const{
        int len=cost(k,p,z),hleft=2*hp-1;
        if(k==4)return min(fuel,hleft)-len;
        return min((k<2?fuel:hleft)-len,(k<2?hleft:fuel)-len-max(1,required[z][k]));
    }
};
}
extern "C" __declspec(dllexport) int identity_samples(const char* grid,int w,int h,int fuel,int hp0,uint32_t seed,int cap,uint8_t* output){
    SitesWorld s(grid,w,h);mt19937 rng(seed);int rows=0;
    for(int episode=0;episode<5;++episode){
        int p=s.start,f=fuel,hp=hp0,old[2]={-1,-1},last=-1;bool got_f=false,got_r=false;
        vector<char> mem(w*h,'?');for(int j=0;j<4;++j)mem[s.site[j]]=j<2?'F':'R';
        int end=min(cap,rows+cap/5);
        for(int t=0;t<160 && min(f,hp)>0 && p!=s.site[4] && rows<end;++t){
            for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){int v=p+x+y*w;mem[v]=grid[v]=='A'?'.':grid[v];}
            int now[2]={min(s.d[0][p],s.d[1][p]),min(s.d[2][p],s.d[3][p])};
            int degree=0;for(int v:s.edge[p])degree+=v>=0;
            if(degree>1 && rng()%100<(degree>2?94:35)){
                int perm[8];auto row=output+rows*(dims+60);
                goal_input(mem.data(),w,h,p,s.site.data(),now,old,last<0?0:dx[last],last<0?0:dy[last],f,hp,row,perm);
                auto taxi=[&](int u){return abs(u%w-p%w)+abs(u/w-p/w);};
                for(int j=0;j<5;++j){int k=j;if(j<4&&taxi(s.site[j/2*2+1])<taxi(s.site[j/2*2]))k^=1;
                    auto labels=row+dims+j*12;
                    for(int a=0;a<8;++a){int v=s.edge[p][a];labels[perm[a]]=v<0?3:s.d[k][v]-s.d[k][p]+1;}
                    labels[8]=min(s.d[k][p],255);
                    for(int g=0;g<3;++g)labels[9+g]=clamp(s.margin(k,p,f,hp,g),-64,63)+64;
                }++rows;
            }
            int target=4;double best=-1.e20;
            for(int j=0;j<5;++j){int d=s.d[j][p];if(!d)continue;
                double value=clamp(s.margin(j,p,f,hp,episode%3),-35,35)-.52*d;
                if(episode==0 && j<2 && !got_f)value+=45;
                if(episode==1 && j>=2 && j<4 && !got_r)value+=45;
                if((got_f&&got_r)||(got_f&&episode>=2))value+=j==4?52:0;
                if(value>best){best=value;target=j;}
            }
            bool probe=rng()%100<(episode==4?32u:12u);int selected=-1;double score=-1.e9;
            for(int a=0;a<8;++a){int v=s.edge[p][a];if(v<0)continue;
                double z=(probe?0.:2.*(s.d[target][p]-s.d[target][v]))+(rng()%1000)/1000.;
                if(probe&&last>=0&&dx[last]==-dx[a]&&dy[last]==-dy[a])z-=.65;
                if(z>score){score=z;selected=a;}
            }
            if(selected<0)break;old[0]=now[0];old[1]=now[1];p=s.edge[p][selected];last=selected;--f;if(t%2)--hp;
            if(grid[p]=='F'){got_f=true;f=100;}if(grid[p]=='R'){got_r=true;hp=100;}
        }
    }return rows;
}
