#pragma once
// 连通性、局部结构增量、提议密度与 Metropolis 接受函数。
// C++17；只负责整图 MH 抽样。所有模型定义、估计及门槛由 R 层控制。
// 一次采样调用含一个随机流；两个不同种子的流分别启动，不使用共享随机数状态。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
#include <stdexcept>
using namespace std;
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
struct Edge { int u,v; };
struct Graph {
  int n,m=0,dim,N,cap,stamp=0;
  double *X,*coef,pressure,mixture,degreeCost,dcost=0;
  vector<vector<int>> adj;
  vector<int> loc,sp,visited,que,slot;
  vector<Edge> edges;
  vector<double> f,gd,stat,delta;
  mt19937_64 rng;
  Graph(int n_,int p,double *x,double *b,int seed,int guard,double *args):
    n(n_),dim(p+4),N(n*(n-1)/2),cap(guard),X(x),coef(b),pressure(args[2]),mixture(args[3]),degreeCost(args[4]),
    adj(n),loc(n*n,-1),sp(n*n,0),visited(n,0),que(n),slot(N),f(n+1),gd(n+1),stat(dim),delta(dim),rng(seed) {
    // 固定衰减的 GWESP 与 GWDegree 增量，f[0]=0。
    gd[0]=1.0;
    for(int i=1;i<=n;i++){
      f[i]=f[i-1]+pow(1-exp(-args[0]),i-1);
      gd[i]=gd[i-1]*(1-exp(-args[1]));
    }
  }
  int pick(int k){return int((rng()>>11)*(1.0/9007199254740992.0)*k);}
  double u01(){return ((rng()>>11)+0.5)*(1.0/9007199254740992.0);}
  // R upper.tri 按列存储，从 0 开始编号。
  int ix(int i,int j) const {return i<j ? j*(j-1)/2+i : i*(i-1)/2+j;}
  bool has(int i,int j) const {return loc[i*n+j]>=0;}
  void link(int i,int j){loc[i*n+j]=int(adj[i].size());adj[i].push_back(j);}
  void cut(int i,int j){
    int v=adj[i].back();adj[i][loc[i*n+j]]=v;loc[i*n+v]=loc[i*n+j];
    adj[i].pop_back();loc[i*n+j]=-1;
  }
  // 在不含 ij 的图上计算增边统计；删除时先删边再取负号，保证严格反对称。
  // 同时累加从随机中心选两个邻居的精确提议概率；这项不能漏掉多条二步路径。
  double change(int i,int j,double sign) {
    int di=int(adj[i].size()),dj=int(adj[j].size());
    delta[0]+=sign; delta[1]+=sign*(gd[di]+gd[dj]);
    dcost+=sign*(di+dj);
    int t=0; double w=0,es=0,first=0;
    if(di>dj) swap(i,j);
    for(int k:adj[i]) if(has(j,k)){
      ++t;
      double d=double(adj[k].size());
      w+=2.0/(d*(d-1));
      int a=sp[i*n+k],b=sp[j*n+k];
      first+=(a==0)+(b==0);
      es+=f[a+1]-f[a]+f[b+1]-f[b];
    }
    first+=(t>0);
    delta[2]+=sign*first;
    delta[3]+=sign*(f[t]+es-first);
    int a=ix(i,j);
    for(int l=4;l<dim;l++,a+=N) delta[l]+=sign*X[a];
    return (1-mixture)/N + mixture*w/n;
  }
  // 只缓存现存边的共享伙伴数，添加/移除一条边只影响其所在的三角形。
  void modify(int i,int j,int step){
    if(step<0){cut(i,j);cut(j,i);}
    if(adj[i].size()>adj[j].size())swap(i,j);
    int t=0;
    for(int k:adj[i])if(has(j,k)){
      ++t;sp[i*n+k]+=step;sp[k*n+i]+=step;sp[j*n+k]+=step;sp[k*n+j]+=step;
    }
    sp[i*n+j]=sp[j*n+i]=step>0?t:0;
    if(step>0){link(i,j);link(j,i);}
  }
  // 双向搜索：删边之后若端点仍可达则连通。无预设森林，没有锁定的作者对。
  bool joined(int i,int j) {
    if(adj[i].empty()||adj[j].empty())return false;
    if(stamp>2000000000){fill(visited.begin(),visited.end(),0);stamp=0;}
    stamp++; int a=0,b=1,c=n-1,d=n-2;
    visited[i]=stamp;visited[j]=-stamp;que[0]=i;que[n-1]=j;
    while(a<b && c>d){
      bool left=(b-a<=c-d);
      int v=left?que[a++]:que[c--],side=left?stamp:-stamp;
      for(int k:adj[v]){
        if(visited[k]==-side)return true;
        if(visited[k]!=side){visited[k]=side;if(left)que[b++]=k;else que[d--]=k;}
      }
    }
    return false;
  }
  bool connected() {
    ++stamp;int a=0,b=1;que[0]=0;visited[0]=stamp;
    while(a<b){for(int w:adj[que[a++]]) if(visited[w]!=stamp){que[b++]=w;visited[w]=stamp;}}
    return b==n;
  }
  void setEdge(int r,int i,int j){edges[r]={i,j};slot[ix(i,j)]=r;}
  void append(int i,int j){modify(i,j,1);slot[ix(i,j)]=m;edges.push_back({i,j});m++;}
  void commit(){for(int l=0;l<dim;l++)stat[l]+=delta[l];}
  // Full 模型的全局稠密化代价：-pressure*m(m-1)/(2*n)，无观测 m 的硬约束。
  bool accept(double logratio) {
    for(int l=0;l<dim;l++)logratio+=coef[l]*delta[l];
    logratio-=pressure*delta[0]*(2*m+delta[0]-1)/(2*n);
    // 固定负的拥挤代价抑制极端枢纽；不作可估计的多个高阶星项。
    logratio-=degreeCost*dcost;
    return logratio>=0 || log(u01())<logratio;
  }
  bool proposePair(int &i,int &j){
    if(u01()<mixture){
      int k=pick(n),d=int(adj[k].size());if(d<2)return false;
      int x=pick(d),y=pick(d-1);if(y>=x)y++;
      i=adj[k][x];j=adj[k][y];
    }else{
      i=pick(n);j=pick(n-1);if(j>=i)j++;
    }
    return !has(i,j);
  }
};
