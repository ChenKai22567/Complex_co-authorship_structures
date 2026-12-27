# Model-ready inputs in the original row order.
read_data <- function(){
  f <- fread(file.path(data_dir,"full_count.csv"))
  n <- 1632L
  X <- readRDS(file.path(data_dir,"dyads.rds"))
  e <- as.matrix(f[,.(i,j)])
  y <- f$full_count
  stopifnot(identical(names(f),c("i","j","full_count")),nrow(e)==2189L,
            all(e>=1 & e<=n),all(e[,1]!=e[,2]),!anyDuplicated(dyad(e)),
            all(y==floor(y) & y>0),sum(y)==8478,max(y)==47,
            nrow(X)==choose(n,2),identical(colnames(X),stages[["Model 4"]]),
            is.null(rownames(X)),is.double(X),all(is.finite(X)))
  list(n=n,e=e,y=y,X=X)
}

# 附表也是估计项。标记仅用于排印，代码、矩阵与 CSV 始终用同一 term。
table1 <- c("gwdegree","transweight_sat","impactgap","topicsim","pubcount",
            "strhole","catbreadth","tiespan","leadshare")
tableS4 <- c("nonzero","sum","closed","repeat_esp","atleast(2)","count_mid","high10","tail_sq100")
paper_tables <- function(cf,ic,dest){
  for(kind in c("table_1","table_s4")){
    terms <- if(kind=="table_1")table1 else tableS4
    x <- data.table(term=c(terms,"AIC","BIC"))
    for(nm in names(stages)){
      row <- cf[model==nm]
      stars <- with(row,ifelse(p_raw<.01,"***",ifelse(p_raw<.05,"**",ifelse(p_raw<.10,"*",""))))
      txt <- sprintf("%.3f%s (%.3f)",row$estimate,stars,row$se)
      x[[nm]] <- c(txt[match(terms,row$term)],sprintf("%.1f",ic[model==nm,c(AIC,BIC)]))
    }
    fwrite(x,file.path(dest,paste0(kind,".csv")),eol="\n")
  }
}
read_csv <- function(name) fread(file.path(archive,paste0(name,".csv")))
snapshot <- function(name) readRDS(file.path(archive,paste0(name,".rds")))
check_selected <- function(dest=NULL){
  cf <- read_csv("coefficients")
  ic <- read_csv("information_criteria")
  ds <- read_csv("convergence")
  fits <- snapshot("seed_fits")
  sim <- snapshot("gof_simulations")
  stopifnot(nrow(cf)==59L,nrow(ds)==40L,length(fits)==40L,length(sim)==8L,
    identical(ic$model,names(stages)),all(ic$k==c(13,14,15,17)),
    all(ic$nobs==choose(z$n,2)),all(ic$loglik_mcse>0),
    all(abs(ic$AIC+2*ic$loglik-2*ic$k)<1e-6),
    all(abs(ic$BIC+2*ic$loglik-log(ic$nobs)*ic$k)<1e-6),
    all(ds$pass & ds$max_t<=.30 & ds$min_ess>50 & ds$max_geweke<=3 &
        ds$confidence_radius<1 & ds$distance2<2))
  obs <- network_metrics(z$n,z$e,z$y)
  envelopes <- list()
  for(nm in names(stages)){
    M <- make_model(z,stages[[nm]])
    terms <- names(M$target)
    rows <- cf[model==nm]
    seeds <- c(20260801:20260805,20260811:20260815)
    stopifnot(identical(ds[model==nm,seed],seeds),legal(M,starts[[nm]]),
              identical(terms,rows$term),setequal(terms,c(tableS4,table1[1:2],M$hs)))
    estimates <- lapply(seeds,function(seed)fits[[paste(nm,seed,sep="/")]])
    for(f in estimates)stopifnot(legal(M,f$theta),identical(colnames(f$V),terms),
                                  isSymmetric(f$V),all(diag(chol(f$V))>0))
    B <- do.call(rbind,lapply(estimates,"[[","theta"))
    V <- do.call(rbind,lapply(estimates,function(f)diag(f$V)))
    se <- sqrt(V[1,])
    stopifnot(max(abs(rows$estimate-B[1,]))<1e-10,max(abs(rows$se-se))<1e-10,
              max(abs(rows$p_raw-2*pnorm(-abs(B[1,]/se))))<1e-10)
    ij <- combn(10,2)
    i <- ij[1,]; j <- ij[2,]
    delta <- apply(abs(B[i,]-B[j,])/sqrt(V[i,]+V[j,]),2,max)
    agree <- apply(sign(B),2,function(x)length(unique(x))==1L)
    stopifnot(all(agree),all(delta<=1))
    for(phase in c("screen","replication")){
      id <- paste(nm,phase,sep="/")
      g <- sim[[id]]
      stopifnot(identical(colnames(g$predictive),gof_keys))
      p <- make_gof_envelope(obs,g$predictive,gof_keys,expected_n=1000L)
      q <- make_gof_envelope(M$target,g$sufficient,terms,TRUE,expected_n=1000L)
      stopifnot(p$pass,q$pass,all(g$sufficient[,"nonzero"]==g$predictive[,"nonzero"]),
                all(g$sufficient[,"sum"]==g$predictive[,"total_weight"]),
                all(g$predictive[,"components"]==1))
      envelopes[[id]] <- rbind(cbind(model=nm,phase=phase,type="sufficient",q$table),
                               cbind(model=nm,phase=phase,type="predictive",p$table))
    }
    message(nm,": ",length(terms)," coefficients, 10 seeds and 2 x 1000 simulations checked")
  }
  v <- snapshot("s2_chains")
  db <- snapshot("s3_distributions")
  stopifnot(v$model=="Model 4",db$model==v$model,length(v$draws)==2L,
            all(vapply(v$draws,function(x)nrow(x)==8000 && identical(colnames(x),terms),logical(1))),
            sum(db$group=="Primary")==1000,sum(db$group=="Replication")==1000)
  # Verify both rounds of the pointwise intervals in Figure S3 and its text.
  intervals <- read_csv("s3_intervals")
  stopifnot(nrow(intervals)==142L)
  for(round in c("Primary","Replication")) for(metric in names(db$counts)){
    tab <- intervals[panel==metric & fit==round]
    m <- db$counts[[metric]][db$group %in% c("Observed",round),,drop=FALSE]
    k <- as.integer(sub("[+]","",tab$category))
    values <- as.integer(colnames(m))
    bins <- cbind(m[,match(head(k,-1L),values),drop=FALSE],
                  rowSums(m[,values>=tail(k,1),drop=FALSE]))
    stopifnot(nrow(m)==1001L,all(rowSums(m)==rowSums(bins)))
    pct <- 100*bins/rowSums(m)
    limits <- apply(pct[-1,,drop=FALSE],2,quantile,c(.025,.975),names=FALSE)
    stopifnot(max(abs(pct[1,]-tab$observed_pct))<1e-8,
              max(abs(limits[1,]-tab$p025),abs(limits[2,]-tab$p975))<1e-8,
              all((pct[1,]>=limits[1,] & pct[1,]<=limits[2,])==tab$inside95))
  }
  if(!is.null(dest)){
    fwrite(rbindlist(envelopes),file.path(dest,"gof.csv"),eol="\n")
    paper_tables(cf,ic,dest)
  }
  message("Selected archive OK: 1632 nodes, 2189 ties, 8478 counts, 1330896 dyads.")
}
