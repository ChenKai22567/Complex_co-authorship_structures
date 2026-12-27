covariance_validity <- function(covariance, parameters, relative_tolerance = 1e-10) {
  invalid <- function(reason) list(valid = FALSE, reason = reason,
    minimum_eigenvalue = NA_real_, condition_number = NA_real_)
  if (!is.matrix(covariance) || !all(dim(covariance) == c(parameters, parameters)) ||
      any(!is.finite(covariance)) || any(diag(covariance) <= 0)) {
    return(invalid("协方差维度、有限性或对角方差无效"))
  }
  scale <- max(abs(covariance))
  if (max(abs(covariance - t(covariance))) > relative_tolerance * scale) {
    return(invalid("协方差矩阵不对称"))
  }
  # 这里只对舍入误差范围内的不对称取平均；不会把负特征值投影成正数。
  values <- eigen((covariance + t(covariance)) / 2, symmetric = TRUE, only.values = TRUE)$values
  minimum <- min(values)
  maximum <- max(values)
  valid <- is.finite(minimum) && minimum > relative_tolerance * maximum
  list(valid = valid, minimum_eigenvalue = minimum,
       condition_number = if (minimum > 0) maximum / minimum else Inf,
       reason = if (valid) "PASS" else "协方差不是数值正定满秩矩阵")
}

# 只在得分搜索阶段使用尺度变换与小岭；估计与协方差均按原始链重新计算。
geometry <- function(S,target) {
  V <- cov(S)
  sd <- sqrt(diag(V))
  if(any(!is.finite(sd))||any(sd<=0))stop("ZERO_VARIANCE：当前搜索批次缺少统计变动。")
  R <- cov2cor(V)
  if(rcond(R)<=1e-10)stop("SINGULAR_SEARCH：协方差缩放后仍然近奇异。")
  u <- (target-colMeans(S))/sd
  list(R=R,sd=sd,u=u,d2=sum(u*solve(R,u))/.1,raw=rcond(V))
}
# 只约束负二次参数向零逼近的速度，不给任一作者对的强度项设硬性斜率上限。
# 局部二次模型对单一线性约束有解析解，可同时更新其他参数，避免整体停滞。
advance <- function(g,p,rate=.38,ridge=.012) {
  Q <- g$R+diag(ridge,length(p))
  hz <- drop(solve(Q,g$u))*rate
  j <- match("tail_sq100",names(p))
  bound <- -.40*p[j]*g$sd[j]
  if(hz[j]>bound) {
    v <- solve(Q,as.numeric(seq_along(p)==j))
    hz <- hz-(hz[j]-bound)*v/v[j]
  }
  raw <- hz/g$sd
  caps <- setNames(rep(.15,length(p)),names(p))
  caps["tail_sq100"] <- max(.10,abs(p[j])*.7)
  caps["sum"] <- .05
  caps[intersect(c("tiespanb","leadshare"),names(p))] <- .018
  caps["transweight_sat"] <- .25
  step <- min(1,1/max(abs(raw)/caps),3/max(1e-9,sqrt(sum(hz*(g$R%*%hz)))))
  nextpar <- p+step*raw
  stopifnot(nextpar[j]<0,all(is.finite(nextpar)))
  nextpar
}

# 这里只调整搜索步长，不改目标分布、不裁剪抽样值、不改变最终诊断。
safe_step <- function(M,p,q){
  gain <- function(x){
    a <- x[["sum"]]+max(drop(M$w%*%x[colnames(M$w)]))
    25*max(0,a)^2/(-x[["tail_sq100"]])
  }
  # 沿更新方向逐次回溯，限制单轮尾部线性/二次外推的增长。
  lim <- max(6,gain(p)+.35)
  for(i in seq_len(40L)){
    if(gain(q)<=lim)break
    q <- (q+p)/2
  }
  stopifnot(legal(M,q),gain(q)<=lim)
  q
}

# 双链 t、ESS、Geweke、置信半径和 MC 协方差规则。
library(coda)
full_inference <- function(M,par,information,mcvar) {
  theta <- par
  inv <- solve(information)
  # 将抽样误差折算进参数协方差；这不修正逐步选择偏差或模型错设。
  S <- inv+inv%*%mcvar%*%inv
  S <- (S+t(S))/2
  stopifnot(all(is.finite(theta)),isTRUE(covariance_validity(S,length(theta))$valid))
  se <- sqrt(diag(S))
  list(theta=theta,V=S,table=data.table(term=names(theta),estimate=as.numeric(theta),
    se=as.numeric(se),p_raw=2*pnorm(-abs(theta/se)),lower95=theta-qnorm(.975)*se,upper95=theta+qnorm(.975)*se))
}
# 在当前链均值到观测量已足够近时才做最终的指数重加权。刻意保留原始两条链作诊断。
tilt <- function(D) {
  v <- numeric(ncol(D))
  for(i in 1:20) {
    lw <- drop(D%*%v); w <- exp(lw-max(lw)); w <- w/sum(w)
    mu <- drop(crossprod(w,D))
    Q <- crossprod(D,w*D)-tcrossprod(mu)
    if(any(!is.finite(Q)) || rcond(Q)<1e-10 || 1/sum(w^2)<.50*nrow(D))return(NULL)
    if(max(abs(mu))<1e-6) return(list(shift=v,score=mu,weights=w,I=Q))
    v <- v-drop(solve(Q,mu))
  }
  NULL
}
diagnose <- function(M,par,s1,s2) {
  stopifnot(identical(colnames(s1),names(M$target)),identical(colnames(s2),names(M$target)))
  # 与原流程一样用最终 MCMC 采样点的原始统计量，不对判定 t 和 Geweke 的样本重加权。
  chains <- mcmc.list(lapply(list(s1,s2),function(x)mcmc(sweep(x,2L,M$target,"-"))))
  D <- as.matrix(chains)
  V <- cov(D)
  ess <- coda::effectiveSize(chains)
  tr <- colMeans(D)/sqrt(diag(V))
  per <- rbindlist(lapply(1:2,function(j) {
    s <- chains[[j]]
    data.table(chain=j,term=colnames(s),samples=nrow(s),mean=colMeans(s),sd=apply(s,2L,sd),
      geweke=coda::geweke.diag(s)$z,ess=coda::effectiveSize(s),
      trend=drop(cor(seq_len(nrow(s)),as.matrix(s))),pooled_ess=ess,t_ratio=tr)
  }))
  # Statnet 4.8.1 的 confidence 口径：更新前平方距离小于2，容差协方差为0.1V。
  # 用 99% 椭球保守界（最大广义特征值）替代近零残差时数值不稳定的寻根。
  Vm <- .1*V
  mu <- colMeans(D)
  d2 <- sum(mu*solve(Vm,mu))
  bound <- Inf;fit <- NULL; nextpar <- NULL
  if(is.finite(d2) && d2<2) {
    step <- tilt(D)
    if(!is.null(step)) {
      nextpar <- par+step$shift
      hot <- try(suppressWarnings(ergm:::approx.hotelling.diff.test(chains)),silent=TRUE)
      if(!inherits(hot,"try-error") && !any(hot$novar) && all(is.finite(hot$covariance.x))) {
        mc <- hot$covariance.x*sum(step$weights^2)*nrow(D)
        R <- solve(chol(Vm))
        lambda <- eigen(crossprod(R,mc%*%R),symmetric=TRUE,only.values=TRUE)$values
        q <- as.numeric(ergm:::.qtsq(.99,hot$parameter[["param"]],hot$parameter[["df"]]))
        if(min(lambda)>0 && is.finite(q) && q>0)
          bound <- sqrt(sum(step$score*solve(Vm,step$score)))+sqrt(max(lambda)*q)
        if(isTRUE(bound<1) && legal(M,nextpar))
          fit <- full_inference(M,nextpar,step$I,mc)
      }
    }
  }
  finite <- all(is.finite(c(ess,tr,per$geweke,per$ess)))
  pass <- finite && !is.null(fit) && max(abs(tr))<=.30 && min(ess)>50 && max(abs(per$geweke))<=3
  stats <- data.table(pass=pass,max_t=max(abs(tr)),min_ess=min(ess),max_geweke=max(abs(per$geweke)),
                      max_trend=max(abs(per$trend)),distance2=d2,confidence_radius=bound)
  list(pass=pass,nextpar=nextpar,stats=stats,raw=per,fit=fit,chains=chains)
}

# 与旧项目相同：五个种子，所有参数同号、两两标准化差不超过 1。
stability <- function(fits) {
  x <- do.call(rbind,lapply(fits,function(f) f$fit$theta))
  se <- do.call(rbind,lapply(fits,function(f) sqrt(diag(f$fit$V))))
  stopifnot(nrow(x)==5L,all(is.finite(x)),all(is.finite(se)),all(se>0))
  rbindlist(lapply(seq_len(ncol(x)),function(i) {
    gap <- max(combn(5,2,function(k)abs(diff(x[k,i]))/sqrt(sum(se[k,i]^2))))
    signs <- length(unique(sign(x[,i])))==1L
    data.table(term=colnames(x)[i],min_est=min(x[,i]),max_est=max(x[,i]),
               direction_5_of_5=signs,max_diff_pooled_se=gap,pass=signs&&gap<=1)
  }))
}

# 每个种子两条链，从真实网络和 1632 人的单位路径图分别出发。
# 参数搜索批次不作为正式诊断；每次验证重新预热，两条链采样期间参数固定。
progress <- function(folder,...) {
  msg <- sprintf("[%s] %s",format(Sys.time(),"%F %T"),paste0(...,collapse=""))
  cat(msg,"\n",file=file.path(folder,"worker.log"),append=TRUE)
}
# 只有第三轮唯一问题是 Geweke 才可按旧规则延长一次。不能更换种子、丢弃旧样本或逐块择优。
allow_extension <- function(obj) {
  if(length(obj$history)!=3L||isTRUE(obj$pass))return(FALSE)
  d <- obj$history[[3]]
  isTRUE(d$max_t<=.30 && d$min_ess>50 && is.finite(d$max_geweke) && d$max_geweke>3 &&
         d$distance2<2 && d$confidence_radius<1 && obj$valid_fit)
}
# 从一个断点读取的系数、端点、三列边状态及模拟诊断须与同一公式绑定。
run_seed <- function(M,start,seed,folder,stamp,main) {
  ensure_dir(folder)
  cp <- file.path(folder,"state.rds")
  cache <- if(file.exists(cp))cp else paste0(cp,".prev")
  # 沿用首种子48轮/其余种子12轮的独立搜索与原验证长度。每个种子始终从两个不同网络出发。
  it <- if(main)48L else 12L
  st <- list(key=stamp,k=0L,p=start,ends=lapply(1:2,function(j)chain_start(M,j)),
             pass=FALSE,done=FALSE,history=list(),recent=list(),trace=list())
  if(file.exists(cache)){
    st <- readRDS(cache)
    stopifnot(identical(st$key,stamp),identical(names(st$p),names(M$target)))
    if(st$done)return(st)
  }
  validate <- function(S1,S2,attempt,k){
    # 精度验证仍在未重加权、未标准化的原始样本上完成。
    probe <- diagnose(M,st$p,S1,S2)
    # Inf 表示未形成可用置信半径，细分原因，不将估计失败读作“假设不显著”。
    D <- rbind(S1,S2)
    ok <- probe$stats
    reason <- if(ok$distance2>=2)"DISTANCE" else if(!is.finite(ok$confidence_radius)){
      if(is.null(tilt(sweep(D,2,M$target,"-"))))"TILT_UNAVAILABLE" else "MC_COV_UNAVAILABLE"
    }else if(ok$confidence_radius>=1)"CONFIDENCE" else if(is.null(probe$fit))"ILLEGAL_STEP" else "OK"
    rat <- (colMeans(D)-M$target)/apply(D,2,sd)
    probe$stats[,`:=`(attempt=attempt,confidence_status=reason,
        worst_term=names(which.max(abs(rat))),tail_t=rat[["tail_sq100"]],
        spline_t=rat[[M$basis]],tail_r=cor(D[,"tail_sq100"],D[,M$basis]))]
    st$history[[attempt]] <<- probe$stats
    st$valid_fit <<- !is.null(probe$fit)
    st$pass <<- probe$pass
    atomic_save_rds(list(key=stamp,seed=seed,k=k,sampled=st$p,chains=probe$chains),
                    file.path(folder,paste0("draws",attempt,".rds")))
    atomic_fwrite(rbindlist(st$history),file.path(folder,"diagnostics.csv"))
    atomic_fwrite(probe$raw,file.path(folder,paste0("chains",attempt,".csv")))
    progress(folder,"验证 ",attempt,"：t=",signif(probe$stats$max_t,4),
         " ESS=",round(probe$stats$min_ess,1)," Geweke=",signif(probe$stats$max_geweke,4),
         " radius=",signif(probe$stats$confidence_radius,4)," pass=",probe$pass)
    if(probe$pass){
      st$fit <<- probe$fit
      st$p <<- probe$nextpar
      atomic_fwrite(probe$fit$table,file.path(folder,"coefficients.csv"))
    }
  }

  while(st$k<it+3L && !st$done){
    k <- st$k+1L
    attempt <- k-it
    if(attempt<=0L){
      # 逐步加长搜索批次；最后几轮求局部参数均值，后续验证用独立链重新检验。
      level <- if(k>it-6L)3L else if(k>it-16L)2L else 1L
      n <- c(750L,1050L,1750L)[level]
      gap <- c(2200L,3600L,5200L)[level]
      burn <- if(k==1L)2400000L else c(250000L,400000L,700000L)[level]
    }else{
      n <- c(4000L,8000L,16000L)[attempt]
      gap <- c(4000L,8000L,16000L)[attempt]
      burn <- c(2500000L,5000000L,10000000L)[attempt]
      st$ends <- lapply(1:2,function(j)chain_start(M,j))
    }
    K <- kernel(M,st$p)
    tic <- proc.time()[["elapsed"]]
    parts <- lapply(1:2,function(j){
      file <- file.path(folder,sprintf("pending_%02d_%d.rds",k,j))
      # 长验证按链落盘，避免中断后重复第一条链；每轮身份包含参数及实际起始图。
      id <- key(stamp,k,j,st$p,st$ends[[j]])
      if(attempt>0L && file.exists(file)){
        saved <- readRDS(file);stopifnot(saved$id==id);return(saved$data)
      }
      ans <- draw(M,K,st$ends[[j]],stream(seed,k,j),burn,gap,n)
      if(attempt>0L)atomic_save_rds(list(id=id,data=ans),file)
      ans
    })
    st$ends <- lapply(parts,"[[","e")
    S <- rbind(parts[[1]]$s,parts[[2]]$s)
    g <- geometry(S,M$target)
    dt <- proc.time()[["elapsed"]]-tic
    rec <- data.table(time=format(Sys.time(),"%F %T"),k=k,search_rounds=it,validation=max(0L,attempt),
          samples=n,burn=burn,interval=gap,nonzero=mean(S[,1]),total=mean(S[,"sum"]),
          observed_tail=M$target[["tail_sq100"]],mean_tail=mean(S[,"tail_sq100"]),
          observed_segment=M$target[[M$basis]],mean_segment=mean(S[,M$basis]),
          tail_t=-g$u[["tail_sq100"]],segment_t=-g$u[[M$basis]],tail_r=cor(S[,"tail_sq100"],S[,M$basis]),
          distance2=g$d2,max_t=max(abs(g$u)),rcond=g$raw,elapsed=dt)
    st$trace[[k]] <- cbind(rec,as.data.table(as.list(setNames(st$p,paste0("b_",names(st$p))))))
    atomic_fwrite(rbindlist(st$trace),file.path(folder,"iterations.csv"))
    if(k%%4L==0L||attempt>0L)progress(folder,if(attempt<=0L)paste0("搜索 ",k,"/",it)else
         paste0("验证 ",attempt,"/3")," 边数=",round(rec$nonzero,1)," 总强度=",round(rec$total,1),
         " 尾部参数=",signif(st$p[["tail_sq100"]],4)," 耗时=",round(dt,1),"s")
    st$k <- k
    if(attempt>0L){
      if(g$raw<=1e-10)stop("VALIDATION_SINGULAR：原始矩阵未达条件数保护标准。")
      validate(parts[[1]]$s,parts[[2]]$s,attempt,k)
      if(st$pass || attempt==3L) {
        st$done <- !allow_extension(st)
        atomic_save_rds(st,cp)
        break
      }
    }
    # 更新方向在几何约束域内，不对模拟观测做筛选或剪裁。
    rate <- if(attempt>0L).74 else if(!main).18 else if(level==1L).34 else if(level==2L).26 else .20
    ridge <- if(attempt>0L)1e-5 else if(level==1L).012 else .001
    burst <- attempt<=0 && (max(colMeans(S)[["sum"]],mean(parts[[1]]$s[,"sum"]),
                          mean(parts[[2]]$s[,"sum"]))>1.35*M$target[["sum"]] ||
                         mean(S[,"tail_sq100"])>25*M$target[["tail_sq100"]])
    if(burst){
      # 失败搜索点留痕，回到前一稳定位置。不得用该分支替换任何正式验证或 GOF 样本。
      progress(folder,"搜索异常：保留第 ",k," 轮并缩短步长。")
      atomic_save_rds(list(p=st$p,S=S),file.path(folder,paste0("rejected_search_",k,".rds")))
      st$p <- if(length(st$recent)>1L)st$recent[[length(st$recent)-1L]] else start
      st$p[["tail_sq100"]] <- st$p[["tail_sq100"]]*1.4
      st$ends <- lapply(1:2,function(j)chain_start(M,j))
      st$recent <- list()
      st$reduced <- k+5L
    }else{
      if(attempt<=0 && k<=(st$reduced %||% 0L))rate <- rate/2
      st$p <- safe_step(M,st$p,advance(g,st$p,rate,ridge))
    }
    if(k<=it){
      st$recent <- tail(c(st$recent,list(st$p)),5L)
      if(k==it)st$p <- Reduce("+",st$recent)/length(st$recent)
    }
    atomic_save_rds(st,cp)
  }
  # 唯一允许的额外验证：固定原参数，保留第三轮所有样本，将每链延长至 48000。
  if(!st$done && allow_extension(st)) {
    old <- readRDS(file.path(folder,"draws3.rds"))
    stopifnot(old$key==stamp,identical(old$sampled,st$p))
    K <- kernel(M,st$p)
    blockset <- lapply(1:2,function(j){
      e <- st$ends[[j]]
      blocks <- list(sweep(as.matrix(old$chains[[j]]),2,M$target,"+"))
      for(i in 1:8){
        file <- file.path(folder,sprintf("extra_%d_%02d.rds",j,i))
        id <- key(stamp,st$p,i,j,e)
        if(file.exists(file)) {
          part <- readRDS(file)
          stopifnot(part$id==id)
        }else{
          part <- draw(M,K,e,stream(seed,200L+i,j),16000L,16000L,4000L)
          part$id <- id
          atomic_save_rds(part,file)
        }
        blocks[[i+1L]] <- part$s
        e <- part$e
        progress(folder,"固定参数延长：链 ",j," 第 ",i,"/8 批")
      }
      list(e=e,s=do.call(rbind,blocks))
    })
    stopifnot(all(vapply(blockset,function(x)nrow(x$s)==48000L,logical(1))))
    st$ends <- lapply(blockset,"[[","e")
    validate(blockset[[1]]$s,blockset[[2]]$s,4L,it+4L)
    st$done <- TRUE
    atomic_save_rds(st,cp)
  }
  stopifnot(st$done)
  st
}

# 仅当 48,000 样本的最终判定只剩 Geweke 超标时，才允许延长。
# t、ESS、置信半径、协方差或其他失败均不据此放行。
can_extend <- function(st){
  if(!isTRUE(st$done)||isTRUE(st$pass)||length(st$history)!=4L||!isTRUE(st$valid_fit))return(FALSE)
  a <- st$history[[4L]]
  isTRUE(a$max_t<=.30 && a$min_ess>50 && a$distance2<2 && a$confidence_radius<1 &&
         is.finite(a$max_geweke) && a$max_geweke>3 && a$confidence_status=="OK")
}

# 并行单元是两条独立链，同一条链内所有批次必须顺次接续；不让并行调度改变随机流。
worker_part <- function(req){
  draw(M,req$K,req$e,req$rng,req$gap,req$gap,req$n)
}
open_workers <- function(){
  pool <- parallel::makePSOCKcluster(2L)
  tryCatch({
    # 仅在启动时发送一次整张设计矩阵，每批只传入端点、固定参数及子流。
    parallel::clusterExport(pool,c("M","draw","legal","design","here"),envir=.GlobalEnv)
    parallel::clusterEvalQ(pool,{
      dyn.load(file.path(here,paste0("tail",.Platform$dynlib.ext)))
      TRUE
    })
    pool
  },error=function(err){parallel::stopCluster(pool);stop(err)})
}

# 每个落盘块同时包含两链的结果。起始图、参数、间隔和流不完全匹配则拒绝读入。
paired_block <- function(pool,folder,stamp,seed,k,K,ends,n,gap){
  f <- file.path(folder,sprintf("pair_%02d.rds",k))
  # 原程序已用 201—208 作为延长的批号；从 209 起继续，绝不重复旧子流。
  req <- lapply(1:2,function(j)list(K=K,e=ends[[j]],rng=stream(seed,208L+k,j),n=n,gap=gap))
  id <- key(stamp,seed,k,req)
  cached <- file.exists(f)
  if(cached){
    record <- readRDS(f)
    stopifnot(identical(record$id,id),identical(record$checksum,key(record$parts)))
    parts <- record$parts
  }else{
    parts <- parallel::parLapply(pool,req,worker_part)
  }
  # 交叉核对两张端点图的完整充分统计量，确保增量统计与后续接续状态一致。
  stopifnot(length(parts)==2L)
  for(q in parts)stopifnot(nrow(q$s)==n,identical(colnames(q$s),names(M$target)),
                        all(is.finite(q$s)),sum(q$counts)==as.double(n)*gap,
                        max(abs(direct(M,q$e)-q$s[n,]))<1e-5)
  if(!cached)atomic_save_rds(list(id=id,parts=parts,checksum=key(parts)),f)
  parts
}

# 只读复核原始双链：首批、复验和加长链均使用同一组诊断公式。
audit_draws <- function(st,raw,seed,stamp,n){
  stopifnot(identical(st$key,stamp),st$done,raw$key==stamp,raw$seed==seed,legal(M,raw$sampled),
            length(raw$chains)==2L,identical(names(st$p),names(M$target)))
  for(j in 1:2){
    C <- as.matrix(raw$chains[[j]])
    stopifnot(identical(colnames(C),names(M$target)),nrow(C)==n,all(is.finite(C)),
              max(abs(direct(M,st$ends[[j]])-M$target-C[n,]))<1e-5)
  }
  S <- do.call(rbind,lapply(raw$chains,as.matrix))
  # 保留原来的两链有效样本数求和、取各项最小值的口径；Geweke 在每条链分别计算。
  ess <- min(Reduce("+",lapply(raw$chains,coda::effectiveSize)))
  ge <- max(abs(unlist(lapply(raw$chains,function(s)coda::geweke.diag(s)$z))))
  tr <- max(abs(colMeans(S)/apply(S,2,sd)))
  dist2 <- sum(colMeans(S)*solve(.1*cov(S),colMeans(S)))
  last <- tail(st$history,1L)[[1L]]
  stopifnot(abs(ess-last$min_ess)<1e-4,abs(ge-last$max_geweke)<1e-6,
            abs(tr-last$max_t)<1e-6,abs(dist2-last$distance2)<1e-6,
            st$pass==last$pass)
  if(st$pass){
    se <- sqrt(diag(st$fit$V))
    stopifnot(ge<=3,ess>50,tr<=.30,dist2<2,last$confidence_radius<1,legal(M,st$p),
              isTRUE(st$valid_fit),identical(st$fit$theta,st$p),
              min(eigen(st$fit$V,symmetric=TRUE,only.values=TRUE)$values)>0,
              identical(st$fit$table$term,names(st$p)),
              max(abs(st$fit$table$estimate-st$p))<1e-7,
              max(abs(st$fit$table$se-se))<1e-7,
              max(abs(st$fit$table$p_raw-2*pnorm(-abs(st$p/se))))<1e-9)
  }else stopifnot(identical(st$p,raw$sampled))
  invisible(TRUE)
}

# 检查终点及原始链的来源。第4次验证须逐行保留第3次验证的16,000个抽样值。
read_original <- function(folder,seed,stamp){
  st <- readRDS(file.path(folder,"state.rds"))
  attempt <- length(st$history)
  stopifnot(attempt%in%1:4,st$history[[attempt]]$attempt==attempt)
  raw <- readRDS(file.path(folder,paste0("draws",attempt,".rds")))
  if(attempt==4L){
    prior <- readRDS(file.path(folder,"draws3.rds"))
    stopifnot(prior$key==stamp,identical(raw$sampled,prior$sampled))
    for(j in 1:2)stopifnot(max(abs(as.matrix(raw$chains[[j]])[1:16000,]-
                                        as.matrix(prior$chains[[j]])))<1e-6)
  }
  audit_draws(st,raw,seed,stamp,c(4000L,8000L,16000L,48000L)[attempt])
  list(st=st,raw=raw)
}

# 固定原第4轮的采样参数和图端点。新统计量与旧抽样相隔同样的 16,000 次转移。
# 两链各补 24×4,000 次，一次性完成才判定；不截断链首、不抽取有利窗口。
extend_pair <- function(item,seed,folder,phase){
  st <- item$st
  raw <- item$raw
  stopifnot(can_extend(st),identical(st$p,raw$sampled))
  stamp <- key(in_id,phase,st$key,seed,st$p,st$ends,budget)
  folder <- ensure_dir(folder)
  target <- file.path(folder,"extension.rds")
  if(file.exists(target)){
    answer <- readRDS(target)
    stopifnot(answer$stamp==stamp)
  }else{
    K <- kernel(M,st$p)
    ends <- st$ends
    blocks <- vector("list",budget$blocks)
    pool <- open_workers()
    on.exit(if(!is.null(pool))parallel::stopCluster(pool))
    for(k in seq_len(budget$blocks)){
      blocks[[k]] <- paired_block(pool,folder,stamp,seed,k,K,ends,budget$block_n,budget$gap)
      ends <- lapply(blocks[[k]],"[[","e")
      emit(phase,"EXTENDING",paste0("seed=",seed," | pairs=",k,"/",budget$blocks,
           " | draws/chain=",budget$previous+k*budget$block_n,"/",budget$final_n))
    }
    parallel::stopCluster(pool)
    pool <- NULL
    all_stats <- lapply(1:2,function(j){
      # draws4 是已减观测目标的链；补回目标后才可与新批次未中心化的统计合并。
      prior <- sweep(as.matrix(raw$chains[[j]]),2L,M$target,"+")
      rows <- c(list(prior),lapply(blocks,function(pair)pair[[j]]$s))
      do.call(rbind,rows)
    })
    stopifnot(all(vapply(all_stats,nrow,integer(1))==budget$final_n))
    emit(phase,"RECHECK_ALL",paste0("seed=",seed," | n=2x",budget$final_n))
    stopifnot(geometry(rbind(all_stats[[1]],all_stats[[2]]),M$target)$raw>1e-10)
    probe <- diagnose(M,st$p,all_stats[[1]],all_stats[[2]])
    # 输出最终结果只使用已核验的完整样本。达不到任何原门槛，都不得进入 GOF。
    probe$stats[,attempt:=5L]
    st$ends <- ends
    st$history[[5L]] <- probe$stats
    st$pass <- isTRUE(probe$pass)
    st$valid_fit <- !is.null(probe$fit)
    if(st$pass){
      st$fit <- probe$fit
      st$p <- probe$nextpar
    }
    result <- list(key=stamp,seed=seed,sampled=raw$sampled,chains=probe$chains)
    st$key <- stamp
    answer <- list(stamp=stamp,st=st,raw=result,per=probe$raw)
  }
  # 保存前与每次恢复后，核验完整旧链为新链前缀、端点正确、所有指标可从链独立重算。
  stopifnot(identical(answer$raw$sampled,raw$sampled))
  for(j in 1:2)stopifnot(max(abs(as.matrix(answer$raw$chains[[j]])[seq_len(budget$previous),]-
                                    as.matrix(raw$chains[[j]])))<1e-6)
  audit_draws(answer$st,answer$raw,seed,stamp,budget$final_n)
  if(!file.exists(target))atomic_save_rds(answer,target)
  atomic_fwrite(answer$per,file.path(folder,"chains5.csv"))
  atomic_fwrite(rbindlist(answer$st$history,fill=TRUE),file.path(folder,"diagnostics.csv"))
  answer$st
}
