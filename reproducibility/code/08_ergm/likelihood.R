# 似然基准：每个作者对以 p 出现；正权为按指数倾斜的整数分布，再条件于整图连通。
# 不能从所有参数为零出发：Geometric 参考下无界权重的配分函数会发散。
N <- choose(z$n,2L)
ic_id <- key(fit_hash,rec_sha(file.path(study,"likelihood.R")))
ic_dir <- file.path(batch,paste0("ic_",substr(ic_id,1,12)))

# 逐一处理已发现顶点。还剩 u 个未发现顶点时，新发现数为 Binomial(u,p)。
# 若已发现的顶点用完，且仍有未发现者，这一分支不可能连通，丢弃其概率质量。
connected_probability <- function(n,p){
  max_new <- min(n-1L,120L)
  P <- vapply(0:max_new,function(k)dbinom(k,0:(n-1L),p),numeric(n))
  state <- numeric(n)
  state[n] <- 1
  for(t in 1:(n-1L)){
    size <- length(state)
    a <- numeric(size-1L)
    for(k in 0:min(max_new,size-1L)){
      j <- seq_len(min(size-1L,size-k))
      a[j] <- a[j]+state[j+k]*P[j+k,k+1L]
    }
    state <- a
  }
  # 省略的极端转移概率用并集界核验，相对误差上限不影响报告位数。
  err <- (n-1)*pbinom(max_new,n-1L,p,lower.tail=FALSE)
  stopifnot(length(state)==1L,state>0,state<=1,err<1e-12*state)
  state
}

# 两个固定项在五列完全相同，仅从已知基准到首列时逐步引入。
# 源码 Graph::accept 使用 -2*choose(m,2)/n - 0.04*sum_i choose(d_i,2)。
penalty <- function(g,n){
  deg <- tabulate(g[,1:2],nbins=n)
  -unname(design[3L])*choose(nrow(g),2)/n-unname(design[5L])*sum(deg*(deg-1)/2)
}
reference <- function(M){
  p <- 1/768
  a <- setNames(numeric(length(M$target)),names(M$target))
  a["sum"] <- log(.74)
  a["tail_sq100"] <- -.10
  weights <- 1:500
  mass <- sum(exp(a["sum"]*weights+a["tail_sq100"]*(pmax(weights-20,0)/10)^2))
  stopifnot(.74^501/(1-.74)<1e-50*mass)
  a["nonzero"] <- qlogis(p)-log(mass)
  prob <- connected_probability(M$n,p)
  logZ <- log(prob)-N*log1p(-p)
  list(a=a,logZ=logZ,loglik=sum(a*M$target)-logZ,p=p,conn=prob)
}

# 路径参数 s 从 0 到 1。每个新项在父模型参数向量中补零；零系数不改变支持集。
# 只有锚点段的固定惩罚由 0 变为 1。独立函数环境避免更改正式模拟器的 design。
thermal_kernel <- function(fraction){
  stopifnot(fraction>=0,fraction<=1)
  local <- new.env(parent=.GlobalEnv)
  local$design <- design
  local$design[c(3L,5L)] <- design[c(3L,5L)]*fraction
  local$draw <- draw
  environment(local$draw) <- local
  local$draw
}

# 分段二点 Gauss-Legendre 求积；每个节点保存两条独立路径的导数和自相关修正后的标准误。
grid <- function(segments){
  u <- c(.5-.5/sqrt(3),.5+.5/sqrt(3))
  as.numeric(outer(u,seq_len(segments)-1L,"+"))/segments
}
point <- function(M,from,to,anchor,t,e,seed,burn,gap,n){
  change <- to-from
  beta <- from+t*change
  stopifnot(legal(M,beta))
  draw_local <- thermal_kernel(if(anchor)t else 1)
  K <- kernel(M,beta)
  obs <- sum(change*M$target)+if(anchor)penalty(M$obs,M$n) else 0
  # 锚点段须从各张模拟图重新计算惩罚，不用观测度分布代替。小块采样限制内存。
  chunk <- if(anchor)100L else n
  stopifnot(n%%chunk==0L)
  score <- numeric(n)
  for(i in seq_len(n%/%chunk)){
    x <- draw_local(M,K,e,stream(seed,i,1L),if(i==1L)burn else gap,gap,chunk,if(anchor)1L else 0L)
    e <- x$e
    v <- drop(x$s%*%change)
    if(anchor)v <- v+vapply(x$states,penalty,numeric(1),n=M$n)
    score[(i-1L)*chunk+seq_len(chunk)] <- obs-v
  }
  stopifnot(all(is.finite(score)),sd(score)>0)
  ess <- min(n,as.numeric(coda::effectiveSize(coda::mcmc(score))))
  stopifnot(is.finite(ess),ess>0)
  list(e=e,avg=mean(score),mcvar=var(score)/ess,ess=ess)
}

# 每一段的两个方向从不同拓扑开始，沿相反顺序积分。每个节点单独保存以便恢复。
quadrature <- function(M,from,to,anchor,index,level,where){
  segments <- if(anchor)c(8L,16L,32L)[level] else c(5L,10L,20L)[level]
  n <- c(1500L,3000L,5000L)[level]
  gap <- c(4000L,6000L,9000L)[level]
  burn <- c(3000000L,6000000L,10000000L)[level]
  t <- grid(segments)
  rows <- list()
  for(j in 1:2){
    e <- chain_start(M,j)
    way <- if(j==1L)seq_along(t) else rev(seq_along(t))
    for(k in way){
      # 每段、网格、方向、节点均有不重叠子流；未沿用拟合或 GOF 的随机起点。
      seed <- as.integer(20400000+index*10000+level*1000+j*100+k)
      id <- key(ic_id,from,to,anchor,t[k],e,seed,burn,gap,n)
      f <- file.path(where,sprintf("G%d_D%d_N%03d.rds",level,j,k))
      if(file.exists(f)){
        val <- readRDS(f)
        stopifnot(identical(val$id,id))
      }else{
        val <- point(M,from,to,anchor,t[k],e,seed,burn,gap,n)
        val$id <- id
        atomic_save_rds(val,f)
      }
      e <- val$e
      rows[[length(rows)+1L]] <- data.table(level=level,direction=j,point=k,t=t[k],
                  avg=val$avg,mcvar=val$mcvar,ess=val$ess,draws=n,gap=gap)
      atomic_fwrite(rbindlist(rows),file.path(where,paste0("grid",level,".csv")))
    }
  }
  values <- rbindlist(rows)
  main <- values[,.(integral=mean(avg),se=sqrt(sum(mcvar))/.N),by=direction]
  stopifnot(nrow(values)==4L*segments,all(is.finite(main$se)),all(main$se>0))
  # 同时报告正反差及 MCSE；差异较大时用方向差的一半作为保守的不确定度下限。
  delta <- abs(diff(main$integral))
  se <- sqrt(sum(main$se^2))/2
  data.table(level=level,forward=main$integral[1],reverse=main$integral[2],
             diff=delta,value=mean(main$integral),mcse=se,uncertainty=max(se,delta/2),
             min_ess=min(values$ess),direction_ok=delta<=4*2*se)
}

# 比较两档积分网格。只在精度不足时加密一次；不以希望 AIC 下降为由更换模型。
integrate_step <- function(M,from,to,anchor,index,where,df){
  ensure_dir(where)
  runs <- list()
  for(level in 1:3){
    a <- quadrature(M,from,to,anchor,index,level,where)
    runs[[level]] <- a
    atomic_fwrite(rbindlist(runs),file.path(where,"path_check.csv"))
    if(level==1L)next
    b <- runs[[level-1L]]
    shift <- abs(a$value-b$value)
    grid_ok <- shift <= 4*sqrt(a$uncertainty^2+b$uncertainty^2)
    error <- max(a$uncertainty,shift/2)
    ok <- isTRUE(a$direction_ok && grid_ok && a$min_ess>5)
    ambiguous <- !anchor && min(abs(2*a$value-c(2,log(N))*df))<=4*error
    if(level==3L || (ok && !ambiguous))break
  }
  list(delta=a$value,se=a$mcse,uncertainty=error,ok=ok,ambiguous=ambiguous,
       grid_gap=shift,direction_gap=a$diff,level=level)
}

# 小图枚举只作为自动检验。四个标号顶点的 6 个二元组逐一组合，另对三个
# 顶点枚举 0/1/2 边权，比较真实配分函数差与路径积分，验证方向、惩罚和参数惩罚口径。
test_ic <- function(){
  for(n in 2:5){
    edges <- t(combn(n,2))
    bits <- as.matrix(expand.grid(rep(list(0:1),nrow(edges))))
    ok <- apply(bits,1,function(row){
      g <- igraph::make_empty_graph(n,directed=FALSE)
      if(any(row>0))g <- igraph::add_edges(g,as.vector(t(edges[row>0,,drop=FALSE])))
      igraph::is_connected(g)
    })
    for(p in c(.1,.4,.7)){
      positive <- rowSums(bits)
      direct_prob <- sum((p^positive*(1-p)^(nrow(edges)-positive))[ok])
      stopifnot(abs(direct_prob-connected_probability(n,p))<1e-11)
    }
  }
  n <- 3L
  e <- t(combn(n,2))
  y <- as.matrix(expand.grid(rep(list(0:2),3L)))
  y <- y[rowSums(y>0)>=2L,]
  p <- .3
  x <- log(.74)
  a <- qlogis(p)-log(sum(exp(x*(1:2))))
  U <- x*rowSums(y)+a*rowSums(y>0)
  V <- apply(y,1L,function(w)penalty(cbind(e,w)[w>0,,drop=FALSE],n))+.75*rowSums(y>0)+.13*rowSums(y)
  stopifnot(abs(log(sum(exp(U)))-(log(connected_probability(n,p))-3*log1p(-p)))<1e-10)
  exact <- V[1]-log(sum(exp(U+V)))+log(sum(exp(U)))
  approx <- mean(vapply(grid(24L),function(t)V[1]-weighted.mean(V,exp(U+t*V)),numeric(1)))
  stopifnot(abs(exact-approx)<1e-8)
  cat("CONNECTED_ANCHOR_AND_IC_ENUMERATION_OK",exact,approx,"\n")
}

# 每段仅使用数值诊断通过的列。中间列若缺失，则直接桥接最近可用列，绝不填补估计。
read_column <- function(nm){
  f <- file.path(batch,nm,"result.rds")
  if(!file.exists(f))return(NULL)
  x <- readRDS(f)
  s <- fread(file.path(batch,nm,"status.csv"))
  stopifnot(x$id==fit_hash,s$run==fit_hash,s$stage=="VERIFIED",
            identical(x$hs,stages[[nm]]),x$column==nm,
            identical(x$target,make_model(z,x$hs)$target))
  x
}
segment_job <- function(name){
  index <- match(name,names(stages))
  child <- read_column(name)
  if(is.null(child))return(cat("No converged endpoint:",name,"\n"))
  parent <- NULL
  for(i in rev(seq_len(index-1L))){
    parent <- read_column(names(stages)[i])
    if(!is.null(parent))break
  }
  M <- make_model(z,child$hs)
  anchor <- is.null(parent)
  ref_ll <- NA_real_
  if(anchor){
    ref <- reference(M)
    from <- ref$a
    ref_ll <- ref$loglik
    previous <- "anchor"
    df <- length(from)
  }else{
    previous <- parent$column
    from <- child$coef*0
    stopifnot(all(names(parent$coef)%in%names(from)))
    from[names(parent$coef)] <- parent$coef
    df <- length(from)-length(parent$coef)
    stopifnot(df>0L)
  }
  where <- file.path(ic_dir,paste0(previous,"_to_",name))
  val <- integrate_step(M,from,child$coef,anchor,index,where,df)
  x <- data.table(model=name,parent=previous,k=length(from),nobs=N,df=df,
         reference_loglik=ref_ll,gain=val$delta,mcse=val$se,uncertainty=val$uncertainty,
         grid_gap=val$grid_gap,direction_gap=val$direction_gap,level=val$level,
         reliable=val$ok,ambiguous=val$ambiguous,
         delta_AIC=if(anchor)NA_real_ else 2*df-2*val$delta,
         delta_BIC=if(anchor)NA_real_ else log(N)*df-2*val$delta)
  atomic_fwrite(x,file.path(ic_dir,paste0(name,"_step.csv")))
  print(x)
}

# 绝对似然沿连通基准及连续的有效桥累加。若桥接不可靠，留下断点而不伪造绝对值。
report_ic <- function(){
  all_rows <- list()
  for(name in names(stages)){
    f <- file.path(ic_dir,paste0(name,"_step.csv"))
    if(!file.exists(f))next
    t <- fread(f)
    stopifnot(t$model==name,t$nobs==N,t$k==10L+length(stages[[name]]))
    prior_row <- all_rows[[t$parent]]
    if(t$parent=="anchor"){
      base <- t$reference_loglik
      variance <- 0
    }else{
      base <- if(is.null(prior_row))NA_real_ else prior_row$loglik
      variance <- if(is.null(prior_row))NA_real_ else prior_row$loglik_mcse^2
    }
    t[,loglik:=if(reliable)base+gain else NA_real_]
    t[,loglik_mcse:=if(reliable)sqrt(variance+mcse^2) else NA_real_]
    t[,`:=`(AIC=2*k-2*loglik,BIC=log(N)*k-2*loglik)]
    if(!is.null(prior_row) && is.finite(t$loglik)){
      stopifnot(abs(t$AIC-prior_row$AIC-t$delta_AIC)<1e-6,
                abs(t$BIC-prior_row$BIC-t$delta_BIC)<1e-6)
    }
    all_rows[[name]] <- t
  }
  if(length(all_rows))atomic_fwrite(rbindlist(all_rows),file.path(batch,"information_criteria.csv"))
}
ic_entry <- function(op){
  if(op=="test_ic"){
    test_ic()
    for(i in c(1L,4L)){
      M <- make_model(z,stages[[i]])
      to <- origin_point(names(stages)[i],M)
      from <- if(i==1L)reference(M)$a else to*.95
      probe <- point(M,from,to,i==1L,.75,chain_start(M,1L),20477001L,80000L,1800L,200L)
      stopifnot(all(is.finite(c(probe$avg,probe$mcvar))),probe$mcvar>0)
    }
    cat("BOTH_BRIDGE_TYPES_OK\n")
  }else if(op=="report_ic")report_ic() else {
    stopifnot(op%in%paste0("IC_",names(stages)))
    segment_job(sub("^IC_","",op))
  }
}
