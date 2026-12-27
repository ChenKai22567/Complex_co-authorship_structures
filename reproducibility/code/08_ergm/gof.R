# Ten designated network summaries. Connectivity is fixed by the sample space.
gof_keys <- c("nonzero","total_weight","weight_eq_1","weight_ge_2","weight_ge_20",
              "maximum_weight","triangles","components","strength_q90","twopath_q90")

# 将每个中介节点的无序邻居对映回实际边。一次枚举同时得 ESP 和加权二步路径；
# 按20万条二步路径分块，避免稀疏网络每次模拟都分配多个 n×n 稠密阵。
sparse_gof_paths <- function(edge,n,chunk=200000L) {
  m <- nrow(edge)
  origin <- c(edge$i,edge$j); dest <- c(edge$j,edge$i); weight <- rep(edge$weight,2L)
  degree <- tabulate(origin,nbins=n); strength <- numeric(n)
  esp <- integer(m); twopath <- numeric(m)
  if (m) {
    sums <- rowsum(weight,origin,reorder=FALSE)
    strength[as.integer(rownames(sums))] <- as.numeric(sums)
    ord <- order(origin,method="radix"); dest <- dest[ord]; weight <- weight[ord]
    offsets <- c(0,cumsum(as.double(degree)))
    wedge_end <- cumsum(as.double(degree)*(degree-1)/2)
    wedge_start <- c(0,head(wedge_end,-1L))
    keys <- (pmin(edge$i,edge$j)-1)*as.double(n)+pmax(edge$i,edge$j)
    total <- tail(wedge_end,1L)
    if (total>0) for(start in seq(1,total,by=chunk)) {
      pos <- seq(start,min(total,start+chunk-1))
      center <- findInterval(pos-1,wedge_end)+1L
      local <- pos-wedge_start[center]
      hi <- ceiling((1+sqrt(1+8*local))/2)
      lo <- local-(hi-1)*(hi-2)/2
      a <- offsets[center]+lo; b <- offsets[center]+hi
      key <- (pmin(dest[a],dest[b])-1)*as.double(n)+pmax(dest[a],dest[b])
      id <- match(key,keys,nomatch=0L); keep <- id!=0L
      if (!any(keep)) next
      id <- id[keep]; esp <- esp+tabulate(id,nbins=m)
      cap <- pmin(weight[a[keep]],weight[b[keep]])
      maxima <- data.table::data.table(id=id,cap=cap)[,.(cap=max(cap)),by=id]
      twopath[maxima$id] <- pmax(twopath[maxima$id],maxima$cap)
    }
  }
  list(strength=strength,esp=esp,twopath=twopath)
}

network_metrics <- function(n,e,y) {
  stopifnot(ncol(e)==2L,nrow(e)==length(y),length(y)>0L,
            all(is.finite(y)),all(y>=1 & y==floor(y)))
  graph <- igraph::make_empty_graph(n,directed=FALSE)
  graph <- igraph::add_edges(graph,as.vector(t(e)))
  stopifnot(igraph::is_simple(graph),igraph::is_connected(graph))
  paths <- sparse_gof_paths(data.table(i=e[,1],j=e[,2],weight=y),n)
  ans <- c(nonzero=length(y), total_weight=sum(y), weight_eq_1=sum(y==1),
           weight_ge_2=sum(y>=2), weight_ge_20=sum(y>=20), maximum_weight=max(y),
           triangles=sum(paths$esp)/3, components=igraph::components(graph)$no,
           strength_q90=quantile(paths$strength,.90,names=FALSE),
           twopath_q90=quantile(paths$twopath,.90,names=FALSE))
  stopifnot(identical(names(ans),gof_keys))
  ans
}

make_gof_envelope <- function(observed, simulations, key_statistics = character(),
                              require_all_95 = FALSE,
                              envelope = .95, key_envelope = .99,
                              expected_n = nrow(as.matrix(simulations))) {
  simulations <- as.matrix(simulations)
  # 不允许 na.rm 隐藏缺失网络，也不允许缺失关键列时将空集判为通过。
  if (!is.numeric(simulations) || !length(observed) || !all(is.finite(observed)) ||
      !isTRUE(expected_n >= 2L) || !identical(as.integer(nrow(simulations)), as.integer(expected_n)) ||
      is.null(names(observed)) || anyNA(names(observed)) || any(!nzchar(names(observed))) ||
      anyDuplicated(names(observed)) || anyDuplicated(colnames(simulations)) ||
      !setequal(colnames(simulations), names(observed)) ||
      !all(key_statistics %in% names(observed)) || !all(is.finite(simulations))) {
    stop("INCOMPLETE_GOF: 模拟行数、统计项名称、关键项或有限值不满足要求。", call.=FALSE)
  }
  simulations <- simulations[, names(observed), drop = FALSE]
  # 使用唯一配置中的中央区间宽度；列名沿用95/99以兼容既有输出。
  if (!is.finite(envelope) || !is.finite(key_envelope) ||
      envelope <= 0 || envelope >= 1 || key_envelope <= 0 || key_envelope >= 1)
    stop("GOF包络宽度必须在0与1之间。", call. = FALSE)
  lower95 <- apply(simulations, 2L, stats::quantile, (1 - envelope) / 2, type = 7L)
  upper95 <- apply(simulations, 2L, stats::quantile, (1 + envelope) / 2, type = 7L)
  lower99 <- apply(simulations, 2L, stats::quantile, (1 - key_envelope) / 2, type = 7L)
  upper99 <- apply(simulations, 2L, stats::quantile, (1 + key_envelope) / 2, type = 7L)
  table <- data.table::data.table(
    statistic = names(observed),
    observed = as.numeric(observed),
    finite_networks = as.integer(colSums(is.finite(simulations))),
    simulated_mean = colMeans(simulations, na.rm = TRUE),
    simulated_sd = apply(simulations, 2L, stats::sd, na.rm = TRUE),
    lower95 = as.numeric(lower95), upper95 = as.numeric(upper95),
    lower99 = as.numeric(lower99), upper99 = as.numeric(upper99)
  )
  table[, `:=`(
    inside95 = is.finite(observed) & observed >= lower95 & observed <= upper95,
    inside99 = is.finite(observed) & observed >= lower99 & observed <= upper99,
    key_statistic = statistic %in% key_statistics,
    all_95_required = isTRUE(require_all_95),
    envelope_probability = envelope, key_envelope_probability = key_envelope
  )]
  key_pass <- !length(key_statistics) || all(table[key_statistic == TRUE, inside99])
  all_95_pass <- !isTRUE(require_all_95) || all(table$inside95)
  list(table = table, pass = isTRUE(key_pass) && isTRUE(all_95_pass))
}


gof_compare <- function(M,z,G,stats,folder) {
  stopifnot(nrow(G)==1000L,nrow(stats)==1000L)
  obs <- network_metrics(M$n,z$e,z$y)
  a <- make_gof_envelope(obs,G,key_statistics=gof_keys,expected_n=1000L)
  b <- make_gof_envelope(M$full,stats,names(M$full),require_all_95=TRUE,expected_n=1000L)
  guards <- max(G[,"total_weight"])<=20*obs[["total_weight"]] &&
            max(G[,"maximum_weight"])<=20*obs[["maximum_weight"]]
  a$table[,role:=ifelse(statistic=="components","SUPPORT_IDENTITY","PREDICTIVE_KEY")]
  fwrite(a$table,file.path(folder,"predictive.csv"))
  fwrite(b$table,file.path(folder,"sufficient.csv"))
  save <- data.table(nsim=1000L,guard=guards,predictive99=a$pass,sufficient95=b$pass,
            pass=a$pass&&b$pass&&guards)
  fwrite(save,file.path(folder,"status.csv"))
  fwrite(data.table(max_sim_total=max(G[,"total_weight"]),max_sim_edge=max(G[,"maximum_weight"]),
         over_total=sum(G[,"total_weight"]>20*obs[["total_weight"]]),
         over_edge=sum(G[,"maximum_weight"]>20*obs[["maximum_weight"]])),
         file.path(folder,"guard.csv"))
  if(!save$pass)progress(folder,"GOF 未通过：",paste(c(a$table[key_statistic==TRUE & inside99==FALSE,statistic],
       b$table[inside95==FALSE,statistic],if(!guards)"weight guard"),collapse=";"))
  save$pass
}


# 仅对已经通过五个种子和方向一致性的模型开启。筛查与逐步最终验证用不同的子流。
evaluate_gof <- function(M,fit,folder,phase){
  ensure_dir(folder)
  K <- kernel(M,fit$primary$p)
  id <- key(fit$id,fit$primary$p,phase,1000L)
  simseed <- if(phase=="screen")20310106L else 20310306L
  pieces <- vector("list",50L)
  for(j in 1:2){
    e <- chain_start(M,j)
    for(k in 1:25){
      i <- (j-1L)*25L+k
      file <- file.path(folder,sprintf("batch_%02d.rds",i))
      batch <- key(id,j,k,e)
      if(file.exists(file)){
        q <- readRDS(file)
        stopifnot(q$key==batch,nrow(q$stats)==20L,length(q$states)==20L)
      }else{
        # 两条链分别从观测图和路径图出发；边及权重同步抽样，不回填观察边。
        v <- draw(M,K,e,stream(simseed,k,j),if(k==1L)8000000L else 150000L,
                  150000L,20L,keep=1L)
        gg <- do.call(rbind,lapply(v$states,function(y)network_metrics(M$n,y[,1:2,drop=FALSE],y[,3])))
        stopifnot(all(v$s[,"nonzero"]==gg[,"nonzero"]),all(v$s[,"sum"]==gg[,"total_weight"]),
                  max(abs(direct(M,v$e)-v$s[20,]))<1e-5)
        q <- list(key=batch,stats=v$s,G=gg,states=v$states)
        atomic_save_rds(q,file)
      }
      pieces[[i]] <- q[c("stats","G")]
      e <- q$states[[20L]]
      if(i%%5L==0L)progress(folder,"整网模拟 ",i*20L,"/1000")
    }
  }
  G <- do.call(rbind,lapply(pieces,"[[","G"))
  stats <- do.call(rbind,lapply(pieces,"[[","stats"))
  ok <- gof_compare(M,z,G,stats,folder)
  more <- fread(file.path(folder,"predictive.csv"))
  notes <- c(more[key_statistic & !inside99,statistic],
             fread(file.path(folder,"sufficient.csv"))[inside95==FALSE,statistic],
             if(!fread(file.path(folder,"status.csv"))$guard)"WEIGHT_GUARD")
  list(pass=ok,why=paste(unique(notes),collapse=";"))
}
