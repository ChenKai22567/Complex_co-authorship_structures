// Connected Full-count valued ERGM: high10 and transweight_sat, scale 5.
// Parameter order matches direct() in model.R. A proposal is not a model term.
#include "graph_base.hpp"
#include <limits>
struct Joint : Graph {
  int nw,wdim,idxTW;
  double *W,*b;           // 自然参数，除尾部二次项按 100 缩放外均在原统计量尺度。
  vector<int> w;          // 未连边用 0；无向边只保存一次。
  vector<double> ws;      // 累积总和、阈值数、强度协变量和 TW。
  double phi[256]; // 仅缓存 0~255 的闭合贡献，不截断超过 255 的权重。
  double qcache[256];     // 仅缓存小整数的提议概率；大数同一公式现场计算。
  Joint(int n_,int p,double *xx,double *coef,int seed,int cap,double *d,int nW,double *ww):
    Graph(n_,p,xx,coef,seed,cap,d),nw(nW),
    wdim(5+nw+1),idxTW(wdim-1),W(ww),b(coef+dim),w(N,0),ws(wdim,0) {
    if(!(b[3]<0))throw runtime_error("invalid tail_sq100");
    for(int i=1;i<256;i++)qcache[i]=logq0(i);
    for(int i=0;i<256;i++)phi[i]=closureRaw(i);
  }
  // 生成严格位于 (0,1) 的随机数。以两种几何分布的混合作**提议**，并非拟合分布。
  double openU(){return ((rng()>>12)+.5)/4503599627370496.0;}
  int proposal(){return 1+int(floor(log(openU())/(openU()<.96?log(.75):log(.946))));}
  double logq0(int y)const{
    double a=log(.96*.25)+(y-1)*log(.75);
    double c=log(.04*.054)+(y-1)*log(.946);
    return max(a,c)+log1p(exp(-abs(a-c)));
  }
  double logq(int y) const{return y<256?qcache[y]:logq0(y);}
  // 第五个边分布统计量。高段在 20 以后保持常数。
  double extra(int y)const{
    return double(min(max(y-10,0),10));
  }
  int offset()const{return 5;}
  // 同一条边只对最强瓶颈 T 计分；T=0/1 的贡献为零，已有的二元三角项保持不变。
  double closureRaw(int t)const{
    if(t<=1)return 0.;
    return -expm1(-(t-1)/5.);
  }
  double score(int t)const{return t<256?phi[t]:closureRaw(t);}
  double sqtail(int y)const{double a=max(0,y-20);return a*a/100.;}
  // Δlog 基准计数质量，不含拓扑或三角闭合；0 的贡献严格是零。
  double energy(int id,int y)const{
    if(!y)return 0.;
    double val=b[0]*y+b[1]*(y>=2)+b[2]*min(8,max(y-2,0))+b[3]*sqtail(y)+b[4]*extra(y);
    for(int l=0;l<nw;l++)val+=b[offset()+l]*W[id+l*N]*y;
    return val;
  }
  // 统计量只在接受后提交，避免拒绝时产生舍入和状态偏差。
  void record(int id,int y,int z){
    ws[0]+=z-y;ws[1]+=(z>=2)-(y>=2);
    ws[2]+=min(8,max(z-2,0))-min(8,max(y-2,0));
    ws[3]+=sqtail(z)-sqtail(y);
    ws[4]+=extra(z)-extra(y); // 先在接受率计算，接受之后再记账。
    for(int l=0;l<nw;l++)ws[offset()+l]+=W[id+l*N]*(z-y);
  }
  // min-max-min：每条正边只计其所属三角形中最大的“最弱边”。
  // other() 返回不经过 skip 的最佳二步容量；不把一个三角形重复加给同一条边。
  int other(int i,int j,int skip)const{
    if(adj[i].size()>adj[j].size())swap(i,j);
    int best=0;
    for(int k:adj[i])if(k!=skip && has(j,k))best=max(best,min(w[ix(i,k)],w[ix(j,k)]));
    return best;
  }
  // 只可能影响 ij 自身、以及与其同属三角形的两条邻边。可在增/删边前或后调用。
  double closureDelta(int i,int j,int y,int z)const{
    if(y==z)return 0;
    if(adj[i].size()>adj[j].size())swap(i,j);
    int best=0;double v=0;
    for(int k:adj[i])if(has(j,k)){
      int a=w[ix(i,k)],c=w[ix(j,k)],q=min(a,c);
      best=max(best,q);
      if(q<=min(y,z))continue;
      int u=other(i,k,j),t=other(j,k,i);
      v+=score(min(a,max(u,min(z,c))))-score(min(a,max(u,min(y,c))));
      v+=score(min(c,max(t,min(z,a))))-score(min(c,max(t,min(y,a))));
    }
    return v+score(min(best,z))-score(min(best,y));
  }
  // 只累计饱和加权闭合。被拒绝的提议不更改统计量。
  struct Increment {
    double closure=0.;
    Increment& operator+=(const Increment& q){closure+=q.closure;return *this;}
  };
  Increment lift(int i,int j,int y,int z)const{return {closureDelta(i,j,y,z)};}
  double contribution(const Increment& v)const{return b[idxTW]*v.closure;}
  void addTerms(const Increment& v){ws[idxTW]+=v.closure;}
  // 连通图初态可来自观测、另一种路径图或逐批断点，必须含全部整数边值。
  void load(int i,int j,int y){
    if(i<0||i>=n||j<0||j>=n||i==j||has(i,j)||y<1||m>=cap)throw runtime_error("state");
    int id=ix(i,j);
    change(i,j,1);
    addTerms(lift(i,j,0,y));record(id,0,y);w[id]=y;
    append(i,j);
  }
  // 全局增删和稀有对翻转共用逻辑。全局删边反向密度为 1/m。
  // 定向翻转由固定协变量名单决定，正逆端点选择概率相消，仅计权重提议。
  int toggle(int i,int j,bool focus){
    int id=ix(i,j);
    if(!has(i,j)){
      int z=proposal();
      double prob=change(i,j,1); auto v=lift(i,j,0,z);
      double lr=energy(id,z)+contribution(v)-logq(z)-(focus?0:log((m+1)*prob));
      if(!accept(lr))return 0;
      if(m>=cap)throw runtime_error("density");
      append(i,j);commit();addTerms(v);record(id,0,z);w[id]=z;return 1;
    }
    if(adj[i].size()==1||adj[j].size()==1)return 0;
    int y=w[id],r=slot[id];
    bool tri=sp[i*n+j]>0;
    auto v=lift(i,j,y,0);
    modify(i,j,-1);
    double prob=change(i,j,-1);
    double lr=-energy(id,y)+contribution(v)+logq(y)+(focus?0:log(m*prob));
    if(accept(lr)&&(tri||joined(i,j))){
      Edge last=edges.back();setEdge(r,last.u,last.v);edges.pop_back();m--;
      commit();addTerms(v);record(id,y,0);w[id]=0;return 2;
    }
    modify(i,j,1);return 0;
  }
  // 将 ij 端点 j 改为 k，权重沿用；逆操作选中相同边与方向的概率完全相同。
  int rewire(){
    int r=pick(m),i=edges[r].u,j=edges[r].v,k=pick(n);
    if(pick(2))swap(i,j);
    if(i==k||has(i,k)||adj[j].size()==1)return 0;
    int a=ix(i,j),d=ix(i,k),y=w[a];
    bool tri=sp[i*n+j]>0;
    auto v=lift(i,j,y,0);
    modify(i,j,-1);w[a]=0;
    change(i,j,-1);change(i,k,1);
    v+=lift(i,k,0,y);
    if(accept(energy(d,y)-energy(a,y)+contribution(v))){
      modify(i,k,1);
      if(tri||joined(i,j)){
        setEdge(r,i,k);w[d]=y;
        commit();addTerms(v);record(a,y,0);record(d,0,y);return 3;
      }
      modify(i,k,-1);
    }
    modify(i,j,1);w[a]=y;return 0;
  }
  // 整体交换两个节点的位置，连同边权一起搬动；共同邻居的两条边也必须交换权重。
  int swapNodes(){
    int i=pick(n),j=pick(n);if(i==j)return 0;
    double logdiff=0.;
    auto diff=[&](int a,int b0) {
      for(int k:adj[a])if(k!=b0){
        int d=ix(a,k),f0=ix(b0,k);
        // 两个方向分开累计，公共边的二元贡献会抵消。
        if(!has(b0,k))for(int l=4;l<dim;l++)delta[l]+=X[f0+(l-4)*N]-X[d+(l-4)*N];
        for(int l=0;l<nw;l++)logdiff+=b[offset()+l]*w[d]*(W[f0+l*N]-W[d+l*N]);
      }
    };
    diff(i,j);diff(j,i);if(!accept(logdiff))return 0;
    vector<int> ai,aj,both;
    for(int k:adj[i])if(k!=j){if(has(j,k))both.push_back(k);else ai.push_back(k);}
    for(int k:adj[j])if(k!=i&&!has(i,k))aj.push_back(k);
    auto swapValues=[&](int k){
      int a=ix(i,k),d=ix(j,k);
      for(int l=0;l<nw;l++)ws[offset()+l]+=(w[a]-w[d])*(W[d+l*N]-W[a+l*N]);
      swap(w[a],w[d]);
    };
    for(int k:ai){swapValues(k);modify(i,k,-1);}
    for(int k:aj){swapValues(k);modify(j,k,-1);}
    for(int k:both)swapValues(k);
    for(int k:ai){modify(j,k,1);setEdge(slot[ix(i,k)],j,k);}
    for(int k:aj){modify(i,k,1);setEdge(slot[ix(j,k)],i,k);}
    // 不带标签的拓扑、权重直方图和 TW 均不变。
    commit();return 4;
  }
  // 一条正边的独立权重提议（有 Hastings 修正），或对称的整数随机游走。
  int valueMove(bool independent,int targeted=-1){
    int id=targeted;
    if(id<0){Edge e=edges[pick(m)];id=ix(e.u,e.v);}
    if(!w[id])return 0;
    Edge e=edges[slot[id]];int y=w[id];
    // 固定混合两种对称步幅，大步帮助长尾边权离开局部峰。无效负值直接拒绝。
    int z=independent?proposal():y+(pick(2)?1:-1)*(1+pick(openU()<.72?4:24));
    if(z<1||z==y)return 0;
    auto v=lift(e.u,e.v,y,z);
    double lr=energy(id,z)-energy(id,y)+contribution(v)+(independent?logq(y)-logq(z):0);
    if(lr<0&&log(openU())>=lr)return 0;
    addTerms(v);record(id,y,z);w[id]=z;return 5;
  }
  // 辅助候选集先均匀抽取，给大权重边更高的刷新概率；精确计入反向选择概率。
  double priority(int id)const{double a=w[id];return 1.+a*a*.25;}
  // 先逐边暂改，包含重叠三角形的相互影响；拒绝时恢复三条原始权重。
  int triangleMove(){
    // 保留候选集和被选中位置：给定这个辅助变量，反向能使用完全相同的边和中介。
    // 同一条边可重复抽到；分母按所有位置而非按去重后的边计算。
    int cnt=openU()<.65?16:1,slots[16],pivot=0;
    double total=0;
    for(int t=0;t<cnt;t++){
      Edge edge=edges[pick(m)];slots[t]=ix(edge.u,edge.v);
      total+=priority(slots[t]);
    }
    double u=openU()*total;
    while(pivot<cnt-1 && (u-=priority(slots[pivot]))>0)++pivot;
    int chosen=slots[pivot];double before=priority(chosen)/total;
    Edge e=edges[slot[chosen]];int i=e.u,j=e.v;
    if(sp[i*n+j]==0)return 0;
    if(adj[i].size()>adj[j].size())swap(i,j);
    int r=pick(sp[i*n+j]),k=-1;
    for(int a:adj[i])if(has(j,a)&&r--==0){k=a;break;}
    if(k<0)throw runtime_error("sp");
    int d=(pick(2)?1:-1)*(1+pick(openU()<.8?4:16)),a[3]={i,i,j},c[3]={j,k,k};
    int ids[3]={ix(i,j),ix(i,k),ix(j,k)};
    // 以非零概率直接提出新的共同最小边权，保留三边相对差值；反向提议完全可计算。
    double lr=0; Increment v;
    if(openU()<.4){
      int lo=min(w[ids[0]],min(w[ids[1]],w[ids[2]])),q=proposal();
      d=q-lo;lr=logq(lo)-logq(q);
    }
    if(!d)return 0;
    for(int id:ids)if(w[id]+d<=0)return 0;
    for(int t=0;t<3;t++){
      int id=ids[t],y=w[id];
      v+=lift(a[t],c[t],y,y+d);lr+=energy(id,y+d)-energy(id,y);w[id]+=d;
    }
    double reverseTotal=0;
    for(int t=0;t<cnt;t++)reverseTotal+=priority(slots[t]);
    lr+=contribution(v)+log(priority(chosen)/reverseTotal/before);
    if(lr<0&&log(openU())>=lr){for(int id:ids)w[id]-=d;return 0;}
    for(int id:ids)record(id,w[id]-d,w[id]);
    addTerms(v);return 6;
  }
  // 约一半为拓扑增删，另有重连、标签互换、正边值和三角整体调整。
  // 全部拒绝步骤计入链；对权重无裁剪，不把单个真实作者对固定在图中。
  int move(int *focus,int size){
    fill(delta.begin(),delta.end(),0.);dcost=0.;
    double u=openU();
    if(u<.22){int i,j;if(!proposePair(i,j))return 0;return toggle(i,j,false);}
    if(u<.44){Edge e=edges[pick(m)];return toggle(e.u,e.v,false);}
    if(u<.46 && size){
      int r=2*pick(size),i=focus[r],j=focus[r+1];
      // 两个核的混合概率与是否有边无关；对特别稀有的作者对也能及时刷新权重。
      if(u<.45)return toggle(i,j,true);
      return valueMove(false,ix(i,j));
    }
    if(u<.65)return rewire();
    if(u<.73)return swapNodes();
    if(u<.86)return valueMove(true);
    if(u<.915)return valueMove(false);
    return triangleMove();
  }
};
// R .C 接口，按批存储统计和可选的整网样本；断点中始终包含最后一张图及其边权。
API void draw_tail(int *s,int *init,double *x,double *W,double *b,double *d,
                    int *focus,double *out,int *last,int *stored,int *events){
  try {
    int n=s[0],m=s[1],cap=s[7],every=s[8],width=1+3*cap;
    Joint g(n,s[2],x,b,s[3],cap,d,s[9],W);
    for(int r=0;r<m;r++)g.load(init[3*r],init[3*r+1],init[3*r+2]);
    if(!g.connected())throw runtime_error("disconnected");
    g.commit();
    auto save=[&](int *a){
      a[0]=g.m;
      for(int k=0;k<g.m;k++){
        Edge e=g.edges[k];
        a[3*k+1]=e.u;a[3*k+2]=e.v;a[3*k+3]=g.w[g.ix(e.u,e.v)];
      }
    };
    for(int r=0;r<s[6];r++){
      int steps=r?s[5]:s[4];
      for(int k=0;k<steps;k++)++events[g.move(focus,s[10])];
      int pos=r*(g.dim+g.wdim);
      for(double t:g.stat)out[pos++]=t;
      for(double t:g.ws)out[pos++]=t;
      if(every&&(r+1)%every==0)save(stored+((r+1)/every-1)*width);
    }
    save(last);
  }catch(...){events[7]=1;}
}
