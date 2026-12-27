# Figure S2 | 按正文 Model 4 的顺序排成九对；每行三对，每对左轨迹、右合并密度。
# 仅使用归档的中心化样本。本脚本不调用 ERGM 拟合，不改变保留样本或抽样间隔。
options(warn=1, digits=15)
if(.Platform$OS.type=="windows") invisible(Sys.setlocale("LC_CTYPE","English_United States.utf8"))
library(grid)

W <- 396; H <- 153.6
ppi <- 600L
font <- "Arial"
size_title <- 6.65; size_sub <- 4.66
size_x <- 5.75; size_y <- 5.55; size_axis <- 5.65
ink <- "#19232D"; gray <- "#394653"
chain_cols <- c("#497FAE","#E79B59")
trace_alpha <- .56; trace_lwd <- .203
dens_lwd <- .94; border_lwd <- .57
zero_trace <- .62; zero_dens <- .62
# 保持 22.80 pt 面板高度。宽度、间距以 0.12 pt 为网格，确保 600 dpi 整数像素对齐。


first_left <- 17.04; pair_pitch <- 132.84
first_top <- 12; row_pitch <- 50.4
panel_h <- 22.80; trace_w <- 55.20; dens_w <- 33.60; in_gap <- 20.40
# 图面名称与正文、系数表一致。
names_in_paper <- c("gwdegree","transweight_sat","impactgap","topicsim","pubcount",
                    "strhole","catbreadth","tiespan","leadshare")
# 每对横纵坐标共享同一统计量尺度，用相同的正、负刻度位置标识偏差。
dev_tick <- c(20,40,120,200,250,250,180,1500,1200)
# 每项高低不同，密度纵轴单独标明原单位，未将峰高缩放成 1。
den_tick <- list(c(0,.03,.06),c(0,.01,.02),c(0,.005,.01),
                 c(0,.002,.004),c(0,.002,.004),c(0,.002,.004),
                 c(0,.003,.006),c(0,.0005,.001),c(0,.0007,.0014))
# 2. 使用脚本相对路径，支持跨设备重绘。
keys <- names_in_paper
output <- figure_dir
v <- readRDS(file.path(archive,"s2_chains.rds"))
# 检查论文中的 Model 4、模型规格、主拟合种子和两条链的来源。
stopifnot(v$model=="Model 4",v$primary==20260801,
          v$stored==8000L,v$gap==8000L,v$warmup==5000000L,length(v$draws)==2L)
for(m in v$draws)stopifnot(identical(dim(m),c(8000L,17L)),all(keys%in%colnames(m)),all(is.finite(m)))
labels <- setNames(names_in_paper,keys)
# 链的原值已经是模拟统计量减去观测值，不再二次居中或缩放。
prepare <- function(i){
  k <- keys[i]
  z <- lapply(v$draws,function(m)m[,k])
  for(j in 1:2){
    rec <- v$trace_checks[v$trace_checks$term==k & v$trace_checks$chain==j,]
    stopifnot(nrow(rec)==1,abs(mean(z[[j]])-rec$mean)<1e-8,abs(sd(z[[j]])-rec$sd)<1e-8)
  }

  both <- unlist(z,use.names=FALSE)

  d <- density(both,bw="nrd0",kernel="gaussian",n=1024L,cut=3)
  stopifnot(abs(sum(diff(d$x)*(head(d$y,-1)+tail(d$y,-1))/2)-1)<.002,
            length(both)==16000,d$n==16000,all(is.finite(d$y)))

  lim <- max(abs(c(both,d$x)))*1.015
  den_max <- max(max(d$y)*1.11,max(den_tick[[i]])*1.065)
  stopifnot(dev_tick[i]<lim)
  list(z=z,d=d,limit=lim,peak=den_max)
}
data9 <- lapply(seq_along(keys),prepare)

pt <- function(x)unit(x/72,"inches")
yy <- function(y)unit(1,"npc")-pt(y)
txt <- function(x,y,t,size=6.2,col=ink,bold=FALSE,h=.5,rot=0){
  grid.text(t,x=pt(x),y=yy(y),hjust=h,vjust=.5,rot=rot,
            gp=gpar(fontfamily=font,fontsize=size,col=col,fontface=if(bold)"bold" else "plain"))
}
seg <- function(a,b,c,d,col=ink,lwd=.57,lty=1){
  grid.segments(pt(a),yy(b),pt(c),yy(d),gp=gpar(col=col,lwd=lwd,lty=lty,lineend="butt"))
}
curve_line <- function(x,y,c,lwd=.6){
  grid.lines(pt(x),yy(y),gp=gpar(col=c,lwd=lwd,linejoin="round",lineend="round"))
}
rect <- function(l,t,r,b,fill=NA,col=NA,lwd=.55){
  grid.rect(pt(l),yy(t),width=pt(r-l),height=pt(b-t),just=c("left","top"),
            gp=gpar(fill=fill,col=col,lwd=lwd))
}
# 数字标记使用真正的负号；原图的科学计数法改为可直接阅读的抽样序号。
nums <- function(v)sub("^-","\u2212",format(v,scientific=FALSE,trim=TRUE,digits=6))

diag_title <- function(x,y,term){
  fs <- size_title
  if(term=="transweight_sat"){
    main <- "transweight"
    subsize <- size_sub

    width_pt <- function(value,s){
      g <- textGrob(value,gp=gpar(fontfamily=font,fontsize=s,fontface="bold"))
      convertWidth(grobWidth(g),"inches",valueOnly=TRUE)*72
    }
    wm <- width_pt(main,fs)
    ws <- width_pt("sat",subsize)
    pad <- .28
    txt(x-(ws+pad)/2,y,main,fs,bold=TRUE)
    txt(x+(wm+pad)/2,y+2.05,"sat",subsize,bold=TRUE)
  }else txt(x,y,labels[[term]],fs,bold=TRUE)
}

# 在所有子图的左、下边缘使用相同的字号和刻度间距。
axes <- function(l,r,t,b,x,xnames,y,ynames){
  rect(l,t,r,b,col=gray,lwd=border_lwd)
  seg(x,b,x,b+1.85,gray,.49)
  txt(x,b+5.9,xnames,size_x,gray)
  seg(l-1.80,y,l,y,gray,.49)
  txt(l-2.60,y,ynames,size_y,gray,h=1)
}
# 4. 左侧双链轨迹与右侧单一黑色合并密度，两图仅用一个标题。
pair <- function(i){
  row <- (i-1)%/%3
  col <- (i-1)%%3
  l <- first_left+col*pair_pitch; r <- l+trace_w
  dl <- r+in_gap; dr <- dl+dens_w
  t <- first_top+row*row_pitch; b <- t+panel_h
  diag_title((l+dr)/2,t-6.4,keys[i])
  p <- data9[[i]]
  lim <- p$limit
  ticks <- c(-1,0,1)*dev_tick[i]

  fx <- function(x)l+.48+(x-1)/(v$stored-1)*(trace_w-.96)
  fy <- function(x)(b+t)/2-x/lim*panel_h/2
  for(j in 1:2){
    signal <- p$z[[j]]
    curve_line(fx(seq_along(signal)),fy(signal),adjustcolor(chain_cols[j],alpha.f=trace_alpha),trace_lwd)
  }

  seg(l,fy(0),r,fy(0),"white",.84)
  seg(l,fy(0),r,fy(0),ink,zero_trace,"43")
  index <- c(1,4000,8000)
  axes(l,r,t,b,fx(index),nums(index),fy(ticks),nums(ticks))

  gx <- function(x)(dl+dr)/2+x/lim*dens_w/2
  gy <- function(y)b-y/p$peak*panel_h
  seg(gx(0),t,gx(0),b,"#8B939C",zero_dens,"43")
  yyval <- den_tick[[i]]

  yl <- vapply(yyval,nums,character(1))
  axes(dl,dr,t,b,gx(ticks),nums(ticks),gy(yyval),yl)
  curve_line(gx(p$d$x),gy(p$d$y),"#161D25",dens_lwd)

  if(row==2){
    txt((l+r)/2,b+13.1,"Retained draw",size_axis)
    txt((dl+dr)/2,b+13.1,"Deviation",size_axis)
  }
}

export_s2 <- function(){
  ragg::agg_jpeg(file.path(output,"figure_s2.jpg"),width=W/72,height=H/72,
                 units="in",res=ppi,quality=100,background="white")
  on.exit(dev.off())
  grid.newpage()
  for(i in seq_along(keys))pair(i)
}
export_s2()
