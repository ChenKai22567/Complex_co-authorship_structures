#!/usr/bin/env Rscript
# Table 1, Table S4 and Figures S2–S3.
options(warn=1)
if(.Platform$OS.type=="windows") invisible(Sys.setlocale("LC_CTYPE","English_United States.utf8"))
Sys.setenv(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
argv <- commandArgs(TRUE)
op <- if(length(argv))argv[1] else "--check"
stopifnot(op%in%c("--check","--rebuild","--tables","--figures","--smoke","--fit","--ic","--all"),
          length(argv)<=if(op=="--fit")2L else 1L)
entry <- sub("^--file=","",grep("^--file=",commandArgs(FALSE),value=TRUE))
study <- dirname(normalizePath(entry,winslash="/",mustWork=TRUE))
base <- dirname(dirname(study))
data_dir <- file.path(base,"data","08_ergm","selected")
result_dir <- file.path(base,"results","08_ergm")
archive <- file.path(result_dir,"selected")
work <- file.path(result_dir,"rerun")
ensure_dir <- function(x){
  if(!dir.exists(x))dir.create(x,recursive=TRUE,showWarnings=FALSE)
  stopifnot(dir.exists(x))
  normalizePath(x,winslash="/")
}
load_part <- function(name)source(file.path(study,name),encoding="UTF-8")
suppressPackageStartupMessages(library(data.table))
setDTthreads(1L)
load_part("model.R")
load_part("gof.R")
load_part("archive.R")
if(op=="--figures"){
  figure_dir <- ensure_dir(file.path(work,"figures"))
  load_part("s2.R")
  load_part("s3.R")
  quit(status=0L)
}
z <- read_data()
if(op=="--rebuild"){
  load_part("features.R")
  rebuild()
  quit(status=0L)
}
starts <- readRDS(file.path(data_dir,"initial_values.rds"))
stopifnot(identical(names(starts),names(stages)))
if(op %in% c("--check","--tables")){
  check_selected(if(op=="--tables")ensure_dir(file.path(work,"tables")) else NULL)
  quit(status=0L)
}
load_part("runtime.R")
load_part("estimation.R")
load_part("fit.R")
load_part("likelihood.R")
if(op=="--smoke"){
  for(nm in names(stages)){
    M <- make_model(z,stages[[nm]])
    K <- kernel(M,origin_point(nm,M))
    for(j in 1:2){
      test <- draw(M,K,chain_start(M,j),stream(20260801,1L,j),20000L,500L,12L,1L)
      for(i in 1:12) stopifnot(max(abs(direct(M,test$states[[i]])-test$s[i,]))<1e-5)
    }
    message(nm,": both starts and 24 recomputed states OK")
  }
  ic_entry("test_ic")
  # 用最终列保存的两条中心化验证链重新推断，检验图、系数和标准误的一致性。
  s2 <- snapshot("s2_chains")
  raw <- lapply(s2$draws,function(x)sweep(x,2,M$target,"+"))
  audit <- diagnose(M,s2$sampling,raw[[1]],raw[[2]])
  endpoint <- snapshot("seed_fits")[["Model 4/20260801"]]
  stopifnot(audit$pass,max(abs(audit$fit$theta-endpoint$theta))<1e-7,
            max(abs(audit$fit$V-endpoint$V))<1e-7)
  message("Model 4: chain-based coefficients and covariance match the archived fit.")
  quit(status=0L)
}
if(op%in%c("--fit","--all")){
  columns <- if(length(argv)==2L)paste("Model",argv[2L]) else names(stages)
  stopifnot(all(columns %in% names(stages)))
  failed <- character()
  for(nm in columns){
    folder <- ensure_dir(file.path(batch,nm))
    M <- make_model(z,stages[[nm]])
    fit_column()
    if(fread(file.path(folder,"status.csv"))$stage!="VERIFIED")failed <- c(failed,nm)
  }
  if(length(failed))stop("Not verified: ",paste(failed,collapse=", "))
}
if(op%in%c("--ic","--all")){
  for(nm in names(stages))stopifnot(!is.null(read_column(nm)))
  for(nm in names(stages))segment_job(nm)
  report_ic()
  ic <- fread(file.path(batch,"information_criteria.csv"))
  stopifnot(nrow(ic)==4L,all(ic$reliable),all(is.finite(ic$AIC)),all(is.finite(ic$BIC)))
  cf <- rbindlist(lapply(names(stages),function(nm)cbind(model=nm,read_column(nm)$tab)))
  paper_tables(cf,ic,batch)
}
