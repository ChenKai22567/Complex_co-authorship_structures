# 断点只绑定本版输入、计算代码和运行环境，绝不写入 selected。
`%||%` <- function(x,y) if(is.null(x))y else x
rec_sha <- function(p)digest::digest(file=p,algo="sha256")
ensure_runtime <- function(){
  stopifnot(requireNamespace("ergm",quietly=TRUE))
  for(name in c("approx.hotelling.diff.test",".qtsq"))
    stopifnot(is.function(getFromNamespace(name,"ergm")))
}
ensure_runtime()
atomic_fwrite <- function(x,path,...) {
  temp <- tempfile(tmpdir=ensure_dir(dirname(path)))
  fwrite(x,temp,...)
  if(!file.rename(temp,path))stop("Cannot replace ",path)
}
# 每次完整写入后再切换版本；若系统中途退出则保留可恢复的上一份。
atomic_save_rds <- function(object,path,compress=FALSE) {
  dir <- ensure_dir(dirname(path))
  tmp <- tempfile("write_",tmpdir=dir)
  saveRDS(object,tmp,compress=compress)
  prev <- paste0(path,".prev")
  if(file.exists(prev) && file.exists(path))unlink(prev)
  if(file.exists(path) && !file.rename(path,prev))stop("不能保留上一次检查点")
  if(!file.rename(tmp,path)){
    if(file.exists(prev))file.rename(prev,path)
    stop("检查点提交失败")
  }
  invisible(path)
}
# 编译产物按内容隔离，Windows 可用 MSVC（原环境）或 Rtools。
build <- function(here){
  old <- setwd(here)
  on.exit(setwd(old))
  lib <- paste0("tail",.Platform$dynlib.ext)
  if(!file.exists(lib)){
    for(f in c("graph_base.hpp","tail.cpp","build_msvc.cmd"))
      stopifnot(file.copy(file.path(study,f),f,overwrite=TRUE))
    win <- .Platform$OS.type=="windows"
    ok <- if(win)system2("cmd.exe",c("/d","/c","build_msvc.cmd")) else 2L
    if(ok==2L)ok <- system2(file.path(R.home("bin"),if(win)"R.exe" else "R"),c("CMD","SHLIB","tail.cpp"))
    stopifnot(ok==0L,file.exists(lib))
  }
  dyn.load(normalizePath(lib))
}
files <- c(list.files(study,pattern="[.](R|cpp|hpp|cmd)$",full.names=TRUE),
           file.path(data_dir,c("full_count.csv","initial_values.rds","dyads.rds")))
versions <- vapply(c("coda","ergm","igraph","network","data.table","Matrix","digest"),
                  function(p)as.character(packageVersion(p)),character(1))
in_id <- fit_hash <- key(vapply(files,rec_sha,character(1),USE.NAMES=FALSE),versions,R.version.string,design,stages)
batch <- ensure_dir(file.path(work,substr(fit_hash,1,12)))
here <- ensure_dir(file.path(batch,"build"))
build(here)
message("Run: ",batch)
