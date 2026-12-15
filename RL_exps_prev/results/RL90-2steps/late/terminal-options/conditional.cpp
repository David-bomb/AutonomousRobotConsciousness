// Posterior generator on connected components of mandatory visible roads.
// The inherited graph, BFS and DSU implement the same eight-move physics.
#include "routes.cpp"
namespace {
struct Rand {uint32_t v;uint32_t get(){v^=v<<13;v^=v>>17;v^=v<<5;return v;}int take(int n){return int(get()%n);}};
using Tile=pair<int,int>;
string grow(const string&view,int w,int h,int g,int family,Rand&r){
    string m=view;m[g]='B';string z=m;for(char&c:z)c=(c=='?'||c=='#')?'#':'.';
    DSU forest(w*h);vector<int>rooms,doors;
    for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
        int p=x+y*w;if(x%2&&y%2){z[p]='.';rooms.push_back(p);continue;}
        if(x%2==y%2)continue;int s=x%2?w:1;
        if(z[p]=='.')forest.join(p-s,p+s);else if(m[p]=='?')doors.push_back(p);
    }
    vector<vector<Tile>>adj(w*h);for(int p:doors){int s=(p%w)%2?w:1,u=forest.root(p-s),v=forest.root(p+s);
        if(u!=v){adj[u].push_back({v,p});adj[v].push_back({u,p});}}
    vector<char>seen(w*h,0);vector<int>stack{forest.root(rooms[r.take(int(rooms.size()))])};seen[stack.back()]=1;
    while(!stack.empty()){
        int j=family==1?r.take(int(stack.size())):int(stack.size())-1,u=stack[j],chosen=-1,k=0;
        for(int i=0;i<int(adj[u].size());i++)if(!seen[adj[u][i].first]&&r.take(++k)==0)chosen=i;
        if(chosen<0){stack[j]=stack.back();stack.pop_back();continue;}
        auto[v,p]=adj[u][chosen];z[p]='.';seen[v]=1;stack.push_back(v);
    }
    if(family==2){vector<int>extra;
        for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){int p=x+w*y;
            if(m[p]=='?'&&z[p]=='#'&&((z[p-1]=='.'&&z[p+1]=='.')||(z[p-w]=='.'&&z[p+w]=='.')))extra.push_back(p);}
        for(int k=min(int(extra.size()),int(doors.size()/9));k>0;k--){int i=r.take(int(extra.size()));z[extra[i]]='.';extra[i]=extra.back();extra.pop_back();}}
    if(family==3){vector<int>centers;
        for(int y=3;y<h-3;y+=4)for(int x=3;x<w-3;x+=4)centers.push_back(x+w*y);
        for(int k=min(int(centers.size()),w*h/110);k>0;k--){int i=r.take(int(centers.size())),p=centers[i],dx=1+r.take(2);bool possible=true;
            for(int j=-1;j<=1;j++)for(int xx=-dx;xx<=dx;xx++)possible&=m[p+j*w+xx]!='#';
            if(possible)for(int j=-1;j<=1;j++)for(int xx=-dx;xx<=dx;xx++)z[p+j*w+xx]='.';
            centers[i]=centers.back();centers.pop_back();}}
    return z;
}
struct Particle{array<D,5>d;double evidence;};
struct Latent{
    string m;int w,h,g;array<int,5>s{};Edges legal;vector<Particle>cloud;
    Latent(const char*obs,int W,int H,int goal):m(obs),w(W),h(H),g(goal){
        int nf=0,nr=2,odd=0,leaves=0,squares=0,seen=0;
        for(int p=0;p<w*h;p++){
            if(m[p]=='F')s[nf++]=p;if(m[p]=='R')s[nr++]=p;int x=p%w,y=p/w;if(!x||!y||x==w-1||y==h-1)continue;
            if(x%2==0&&y%2==0&&m[p]!='?'){seen++;squares+=m[p]!='#';}
            if(x%2&&y%2&&m[p]!='?'){int k=0;bool valid=true;for(int n:{p+1,p-1,p+w,p-w}){valid&=m[n]!='?';k+=m[n]!='#';}if(valid){odd++;leaves+=k==1;}}
        }
        s[4]=g;legal=edges(completion(m,w,h,g,-1),w,h);double leaf=(leaves+1.5)/(odd+8.),sq=(squares+.25)/(seen+6.);
        for(int k=0;k<48;k++){int f=k%4;Rand r{mix(248819u+7919u*k+101u*w+11u*h+7u*g)};auto graph=edges(grow(m,w,h,g,f,r),w,h);
            Particle particle;for(int j=0;j<5;j++)particle.d[j]=bfs(graph,s[j]);
            double fam=1.;if(squares>=1&&f<2)fam=.015;else if(squares==0&&f>=2)fam=.32;
            if(f<2&&odd>12){double expected=f==1?.27:.105;fam*=exp(-min(4.,(leaf-expected)*(leaf-expected)*min(odd,100)*11));}
            if(f==3&&sq>.45)fam*=.12;
            // A generator witness is required for some originally occupied ordinary dot.
            // Marginalize every observed dot rather than reconstructing a fictitious exact A.
            int origins=0,good=0;auto&d=particle.d;for(int p=0;p<w*h;p++)if(m[p]=='.'){
                origins++;bool ok=false;int direct=d[4][p];
                for(int t=0;t<4&&!ok;t++){int lo[]={9,11,13,15},hi[]={13,14,17,18},base[]={28,38,48,58},second[]={7,5,3,1};
                    if(w/2<lo[t]||h/2<lo[t]||w/2>hi[t]||h/2>hi[t]||direct<base[t]||direct>base[t]+26)continue;
                    for(int a=0;a<4&&!ok;a++)for(int b=0;b<4&&!ok;b++)if((a<2)!=(b<2)){
                        int first=d[a][p],leg=d[a][s[b]],last=d[4][s[b]];
                        if(first<4||first>min(27,direct/2)||first+d[4][s[a]]<direct+2||leg<4||leg>43||first+leg+second[t]>=min(100,direct)||leg+last>99||last>93)continue;
                        bool okothers=true;for(int j=0;j<4;j++)if(j!=a&&j!=b)okothers&=d[j][p]>=4&&d[j][p]+d[4][s[j]]>direct;
                        ok=okothers;
                    }
                }good+=ok;
            }
            particle.evidence=fam*(.018+sqrt(double(good)/max(1,origins)));cloud.push_back(move(particle));
        }
    }
};
}
extern "C" __declspec(dllexport) void conditional(const char*obs,int w,int h,int p,int goal,int old,int fuel,int health,int df,int dr,int pf,int pr,double*out){
    thread_local unique_ptr<Latent> board;if(!board||board->m!=obs||board->g!=goal)board=make_unique<Latent>(obs,w,h,goal);
    fill(out,out+8*10,0.);int available=min(fuel,2*health-1);double total=0;
    for(auto&pt:board->cloud){auto&d=pt.d;int fd=min(d[0][p],d[1][p]),rd=min(d[2][p],d[3][p]);int err=abs(fd-df)+abs(rd-dr),de=0;
        if(old>=0&&pf>=0&&pr>=0)de=abs(min(d[0][old],d[1][old])-fd-(pf-df))+abs(min(d[2][old],d[3][old])-rd-(pr-dr));
        double wgt=pt.evidence*exp(-min(30.,.72*err+1.6*de));total+=wgt;
        for(int a=0;a<8;a++){int n=board->legal[p][a];if(n<0)continue;double*z=out+a*10;int dd=d[4][p]-d[4][n];
            z[0]+=wgt*(dd>0);z[1]+=wgt*(dd<0);z[2]+=wgt*(dd>0&&d[4][n]<available);z[3]+=wgt*(d[4][n]<available);
            z[4]+=wgt*(fd>min(d[0][n],d[1][n]));z[5]+=wgt*(rd>min(d[2][n],d[3][n]));
            z[6]+=wgt*exp(-.055*max(0,d[4][n]-available));z[7]+=wgt*(dd>0&&d[4][n]<=available+7);z[8]+=wgt*(err==0&&de==0);z[9]+=wgt*min(150,d[4][n]);}
    }for(int i=0;i<80;i++)out[i]/=max(1e-15,total);
}
