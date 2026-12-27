# 本文的四列；顺序同时决定 R 与 C++ 传递参数的顺序。
stages <- list(
  "Model 1" = c("impactgap","topicsim","catbreadth"),
  "Model 2" = c("impactgap","pubcount","topicsim","catbreadth"),
  "Model 3" = c("impactgap","pubcount","strhole","topicsim","catbreadth"),
  "Model 4" = c("impactgap","pubcount","strhole","topicsim","catbreadth","tiespan","leadshare")
)
design <- c(esp=.70,degree=.50,pressure=2,mix=.50,degreeCost=.04)
# 非零为连边，计数为无上界正整数。连通性是支持集限制。
dyad <- function(e) {j <- pmax(e[,1],e[,2]); (j-1)*(j-2)/2+pmin(e[,1],e[,2])}

# 独立的图统计复算，不使用 C++ 内部的逐次变化量。
graphstats <- function(n,e,X,d=design) {
  g <- igraph::graph_from_edgelist(e,directed=FALSE)
  stopifnot(igraph::is_simple(g),igraph::vcount(g)==n,igraph::is_connected(g))
  deg <- igraph::degree(g)
  A <- igraph::as_adjacency_matrix(g,sparse=TRUE)
  esp <- as.numeric((A%*%A)[e])
  gw <- function(k,a) sum(-expm1(k*log1p(-exp(a*-1)))*exp(a))
  if(!is.null(colnames(X))) v <- colSums(X[dyad(e),,drop=FALSE]) else v <- numeric(0)
  c(nrow(e),gw(deg,d[2]),sum(esp>0),gw(esp,d[1])-sum(esp>0),v) |>
    setNames(c("nonzero","gwdegree","closed","repeat_esp",colnames(X)))
}
shape_stats <- function(y){
  cbind(sum=y,"atleast(2)"=as.numeric(y>=2),count_mid=pmin(pmax(y-2,0),8),
        tail_sq100=(pmax(as.numeric(y)-20,0)/10)^2,high10=pmin(pmax(y-10,0),10))
}
# 直接以观测矩阵独立重算 TW，每条边取最强的二步瓶颈再与自身权重取最小值。
tw_direct <- function(n,e,y) {
  A <- matrix(0,n,n)
  A[e] <- y
  A <- A+t(A)
  v <- vapply(seq_along(y),function(i)max(pmin(A[e[i,1],],A[e[i,2],])),numeric(1))
  excess <- pmax(pmin(y,v)-1,0)
  sum(-expm1(-excess/5))
}
direct <- function(M,state) {
  e <- state[,1:2,drop=FALSE]; y <- state[,3]
  c(graphstats(M$n,e,M$x),colSums(shape_stats(y)),
    colSums(M$w[dyad(e),,drop=FALSE]*y),
    transweight_sat=tw_direct(M$n,e,y))
}
make_model <- function(z,hs){
  stopifnot(any(vapply(stages,identical,logical(1),hs)))
  b <- intersect(c("tiespan","leadshare"),hs)
  a <- setdiff(hs,b)
  M <- list(n=z$n,obs=cbind(z$e,z$y),hs=hs,basis="high10",
            x=z$X[,a,drop=FALSE],w=z$X[,b,drop=FALSE])
  M$target <- M$full <- direct(M,M$obs)
  stopifnot(length(M$target)==10L+length(hs))
  M
}
# 负二次项保证尾部可归一化，不能强行将不合法系数裁为零。
legal <- function(M,p) identical(names(p),names(M$target))&&all(is.finite(p))&&p[['tail_sq100']]<0
chain_start <- function(M,j)if(j==1L)M$obs else cbind(2:M$n,1:(M$n-1L),1L)
key <- function(...)digest::digest(list(...),algo="sha256")
stream <- function(seed,round,chain)as.integer((as.double(seed)*10007+round*17+chain)%%2147483646+1)
kernel <- function(M,p) {
  stopifnot(legal(M,p))
  # 额外抽查固定参数下斜率最大的八对，不依赖网络当前状态；不排除其余任何作者对。
  focus <- matrix(integer(),0L,2L)
  if(ncol(M$w)>0L){
    eta <- drop(M$w%*%p[colnames(M$w)])
    id <- head(order(eta,decreasing=TRUE,method="radix"),8L)
    j <- ceiling((1+sqrt(1+8*id))/2)
    focus <- cbind(id-(j-1)*(j-2)/2,j)
    stopifnot(all(dyad(focus)==id),all(focus[,1]<j),max(j)<=M$n)
  }
  list(beta=p,focus=focus)
}
draw <- function(M,K,e,seed,burn,gap,draws,keep=0L) {
  # 安全线触发时整个批次失败，不把截断的观测当成正常样本。
  cap <- min(10945L,choose(M$n,2))
  width <- 1L+3L*cap
  p <- K$beta
  stopifnot(legal(M,p),ncol(e)==3L,nrow(e)<=cap,all(e[,3]>0),all(e==floor(e)),
            length(p)==4L+ncol(M$x)+5L+ncol(M$w)+1L,
            burn>=0,draws>=1,gap>0,seed>0,as.double(gap)*(draws-1)+burn<2^31)
  S <- as.integer(c(M$n,nrow(e),ncol(M$x),seed,burn,gap,draws,cap,keep,ncol(M$w),nrow(K$focus)))
  e[,1:2] <- e[,1:2]-1L
  h <- .C("draw_tail",S,as.integer(t(e)),as.double(M$x),as.double(M$w),as.double(p),
          as.double(design),as.integer(t(K$focus)-1),
          out=double(draws*length(p)),last=integer(width),
          stored=integer(if(keep>0)(draws%/%keep)*width else 1L),events=integer(8),PACKAGE="tail")
  if(h$events[8]!=0)stop("MCMC_STATE_GUARD：状态异常或网络超过五倍边数。")
  S <- matrix(h$out,draws,byrow=TRUE,dimnames=list(NULL,names(p)))
  stopifnot(all(is.finite(S)),sum(h$events)==burn+(draws-1)*gap)
  if(any(S[-1,1]>=5472.5 & S[-draws,1]>=5472.5))stop("MCMC_DENSE_GUARD：连续过密。")
  unpack <- function(x){
    a <- matrix(x[1L+seq_len(3L*x[1])],ncol=3L,byrow=TRUE)
    a[,1:2] <- a[,1:2]+1L
    a
  }
  states <- if(keep>0)lapply(seq_len(draws%/%keep),function(i)unpack(h$stored[(i-1)*width+seq_len(width)]))
  list(s=S,e=unpack(h$last),states=states,counts=h$events)
}
