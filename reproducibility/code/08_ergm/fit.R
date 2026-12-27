# 每一列使用真正的两轮五种子重估。重新执行时按内容指纹恢复。
budget <- list(previous=48000L,blocks=24L,block_n=4000L,gap=16000L,final_n=144000L)
origin_point <- function(nm,model){
  p <- starts[[nm]]
  stopifnot(legal(model,p))
  p
}
# 旧的检查器只接受 17 或 18 项，递进模型改为核对本列全部真实项及其顺序。
# 对每项检查 45 组种子配对差，沿用同号且不超过一个合并标准误的判据。
ten_check <- function(roots,terms){
  tables <- lapply(c(20260801:20260805,20260811:20260815),function(seed){
    group <- if(seed<=20260805L)"screen" else "replication"
    s <- readRDS(file.path(roots[[group]],"FULL",paste0("seed_",seed),"state.rds"))
    x <- s$fit$table
    stopifnot(s$pass,s$done,identical(x$term,terms),all(is.finite(x$estimate)),
              all(is.finite(x$se) & x$se>0),!anyDuplicated(x$term))
    x
  })
  be <- do.call(rbind,lapply(tables,"[[","estimate"))
  se <- do.call(rbind,lapply(tables,"[[","se"))
  idx <- combn(10L,2L)
  i <- idx[1L,]
  j <- idx[2L,]
  gap <- apply(abs(be[i,]-be[j,])/sqrt(se[i,]^2+se[j,]^2),2L,max)
  same <- apply(sign(be),2L,function(x)length(unique(x))==1L)
  data.table(term=terms,same_sign=same,max_gap=gap,pass=same & gap<=1)
}
emit <- function(phase,stage,info=""){
  x <- data.table(model=nm,phase=phase,stage=stage,detail=info,run=fit_hash,
                  pid=Sys.getpid(),updated=format(Sys.time(),"%FT%T%z"))
  atomic_fwrite(x,file.path(folder,"status.csv"))
  progress(folder,phase," | ",stage," | ",info)
  cat(x$updated,nm,phase,stage,info,"\n")
  flush.console()
  invisible(NULL)
}

# 若原末轮因精度或有效步长未达要求且没有 Geweke 专用续算，则只允许一次数值修正。
# 保留所有失败记录；修正改变采样点时必须重新预热，不能拼接不同参数的链。
precision_check <- function(item,seed,phase,where){
  prior <- item$st
  stopifnot(!prior$pass,prior$done,length(prior$history)==3L,!can_extend(prior))
  old <- do.call(rbind,lapply(item$raw$chains,as.matrix))
  g <- geometry(sweep(old,2L,M$target,"+"),M$target)
  p <- safe_step(M,prior$p,advance(g,prior$p,.65,1e-5))
  # 只允许预设的一次大样本验证，不更换初始网络或原种子。
  stamp <- key(fit_hash,prior$key,"precision",p)
  ensure_dir(where)
  K <- kernel(M,p)
  parts <- lapply(1:2,function(j){
    file <- file.path(where,paste0("precision_chain",j,".rds"))
    ident <- key(stamp,j)
    if(!file.exists(file)){
      v <- draw(M,K,chain_start(M,j),stream(seed,301L,j),20000000L,16000L,48000L)
      atomic_save_rds(list(id=ident,v=v),file)
    }
    x <- readRDS(file)
    stopifnot(x$id==ident,nrow(x$v$s)==48000L)
    x$v
  })
  pair <- lapply(parts,"[[","s")
  stopifnot(geometry(rbind(pair[[1]],pair[[2]]),M$target)$raw>1e-10)
  pr <- diagnose(M,p,pair[[1]],pair[[2]])
  pr$stats[,`:=`(attempt=4L,confidence_status=if(is.null(pr$fit))"PRECISION_FAILED" else "OK")]
  st <- prior
  st$key <- stamp
  st$ends <- lapply(parts,"[[","e")
  st$history[[4L]] <- pr$stats
  st$pass <- isTRUE(pr$pass)
  st$valid_fit <- !is.null(pr$fit)
  st$p <- if(st$pass)pr$nextpar else p
  if(st$pass)st$fit <- pr$fit
  raw <- list(seed=seed,sampled=p,key=stamp,chains=pr$chains)
  audit_draws(st,raw,seed,stamp,48000L)
  atomic_fwrite(pr$raw,file.path(where,"precision_chains.csv"))
  atomic_save_rds(list(st=st,raw=raw),file.path(where,"precision.rds"))
  list(st=st,raw=raw)
}

one_phase <- function(phase){
  seeds <- if(phase=="screen")20260801:20260805 else 20260811:20260815
  part <- ensure_dir(file.path(folder,phase))
  fd <- ensure_dir(file.path(part,"FULL"))
  fits <- rows <- list()
  for(i in seq_along(seeds)){
    seed <- seeds[i]
    sub <- paste0("seed_",seed)
    raw_dir <- file.path(part,"raw",sub)
    p <- if(i==1L)origin_point(nm,M) else fits[[1L]]$p
    stamp <- key(fit_hash,nm,phase,M$hs,M$target,p,seed)
    emit(phase,"SEEDS",paste0(sub," | ",i,"/5"))
    run_seed(M,p,seed,raw_dir,stamp,i==1L)
    item <- read_original(raw_dir,seed,stamp)
    remedy <- "original"
    if(!item$st$pass && length(item$st$history)==3L){
      emit(phase,"PRECISION",sub)
      item <- precision_check(item,seed,phase,file.path(part,"precision",sub))
      remedy <- "precision"
    }
    if(can_extend(item$st)){
      emit(phase,"FIXED_LENGTH",sub)
      st <- extend_pair(item,seed,file.path(part,"long",sub),phase)
      remedy <- paste0(remedy,"+extension")
    }else st <- item$st
    fits[[i]] <- st
    rows[[i]] <- cbind(copy(tail(st$history,1L)[[1L]]),
                      data.table(seed=seed,remedy=remedy,final_key=st$key))
    atomic_fwrite(rbindlist(rows,fill=TRUE),file.path(fd,"five_seeds.csv"))
    atomic_save_rds(st,file.path(fd,sub,"state.rds"))
    if(!st$pass)return(list(ok=FALSE,reason=paste0("diagnostics: ",sub)))
  }
  stab <- stability(fits)
  atomic_fwrite(stab,file.path(fd,"stability.csv"))
  if(!all(stab$pass))return(list(ok=FALSE,reason=paste("stability",paste(stab[pass==FALSE,term],collapse=","))))
  f <- list(pass=TRUE,primary=fits[[1]],hs=M$hs,stability=stab,
            id=key(fit_hash,nm,phase,vapply(fits,"[[",character(1),"key")),
            diagnostics=rbindlist(rows,fill=TRUE))
  atomic_save_rds(f,file.path(fd,"fit.rds"))
  emit(phase,"GOF_1000","50 x 20")
  gt <- file.path(part,"gof")
  g <- evaluate_gof(M,f,gt,phase)
  # 完整模型和简化模型按相同的识别、GOF 标准核验。任何不合格项保留原始文件。
  list(ok=TRUE,gof=g$pass,reason=g$why,fit=f)
}
fit_column <- function(){
  a <- one_phase("screen")
  if(!a$ok)return(emit("screen","STOPPED_DIAGNOSTICS",a$reason))
  b <- one_phase("replication")
  if(!b$ok)return(emit("replication","STOPPED_DIAGNOSTICS",b$reason))
  ten <- ten_check(list(screen=file.path(folder,"screen"),
                        replication=file.path(folder,"replication")),names(M$target))
  atomic_fwrite(ten,file.path(folder,"ten_seed_check.csv"))
  if(!all(ten$pass))return(emit("replication","STOPPED_STABILITY",paste(ten[pass==FALSE,term],collapse=";")))
  res <- list(first=a$fit,second=b$fit,gof=isTRUE(a$gof)&&isTRUE(b$gof),
              reason=paste(a$reason,b$reason),source=fit_hash)
  # 数值收敛和分布复现分开记录，不用 GOF 失败模型推断假设。
  b <- res$first$primary$fit$table
  stopifnot(identical(b$term,names(M$target)),legal(M,res$first$primary$p),
            all(b$se>0),all(is.finite(b$p_raw)),all(abs(b$p_raw-2*pnorm(-abs(b$estimate/b$se)))<1e-8))
  item <- list(id=fit_hash,column=nm,hs=M$hs,code=res$source,target=M$target,
             coef=res$first$primary$p,tab=b,replica=res$second$primary$p,gof=res$gof)
  atomic_fwrite(b,file.path(folder,"coefficients.csv"))
  atomic_save_rds(item,file.path(folder,"result.rds"))
  emit("complete",if(res$gof)"VERIFIED" else "CONVERGED_GOF_LIMITED",res$reason)
}
