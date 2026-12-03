// Distances from F, R and B on the supplied public grid under the stock corner law.
#include <cstdint>
#include <vector>
extern "C" __declspec(dllexport) void distances(const char* cells,int w,int h,int goal,std::int16_t* output){
    const int n=w*h;
    const int dx[8]={0,1,0,-1,1,1,-1,-1},dy[8]={-1,0,1,0,-1,1,1,-1};
    std::vector<int> queue(n);
    for(int mode=0;mode<2;mode++){
        auto open=[&](int x,int y){return x>=0 && x<w && y>=0 && y<h && cells[y*w+x]!='#' && (mode==0 || cells[y*w+x]!='?');};
        for(int symbol=0;symbol<3;symbol++){
            auto d=output+(mode*3+symbol)*n;int head=0,tail=0;
            for(int i=0;i<n;i++){
                d[i]=30000;
                if((symbol==2 ? i==goal : cells[i]==("FR"[symbol])) && open(i%w,i/w)){d[i]=0;queue[tail++]=i;}
            }
            while(head<tail){
                int at=queue[head++],x=at%w,y=at/w;
                for(int a=0;a<8;a++){
                    int xx=x+dx[a],yy=y+dy[a];
                    if(!open(xx,yy) || (dx[a]&&dy[a]&&(!open(x,yy)||!open(xx,y))))continue;
                    int to=yy*w+xx;
                    if(d[to]==30000){d[to]=d[at]+1;queue[tail++]=to;}
                }
            }
        }
    }
}
