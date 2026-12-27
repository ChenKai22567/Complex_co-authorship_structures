# Figure S3. Model 4, primary batch, standardized distributions.
options(warn=1,digits=15)
if(.Platform$OS.type=="windows")invisible(Sys.setlocale("LC_CTYPE","English_United States.utf8"))
library(grid)
out <- figure_dir
db <- readRDS(file.path(archive,"s3_distributions.rds"))
tb <- read.csv(file.path(archive,"s3_intervals.csv"),stringsAsFactors=FALSE,check.names=FALSE)
stopifnot(db$model=="Model 4",db$N==1632L,
          db$group[1]=="Observed",sum(db$group=="Primary")==1000L)
# 物理尺寸：3.5 英寸单栏、四框等大。行间除横轴标题另留空白。
W <- 252; H <- 180; DPI <- 600L
left <- c(20.4,149.4); top <- c(10.8,95.4)
pw <- 98.4; ph <- 52.8
tag_shift <- 8.2; tag_lift <- 6.85
# 折线和白心圆共用一个橙色。半径为圆环中心线半径，实际外半径另加半个环宽。
obs_width <- 1.02
obs_radius <- .81; obs_ring <- .64
interval_radius <- .73; interval_width <- .48
font <- "Arial"
ink <- "#171F27"; edge <- "#384450"
blue <- "#8BAACE"; orange <- "#E79B59"
# 浅蓝填充仅表示一组模拟；灰线采用与 Statnet 一致的逐点分位数。
blue_rim <- "#37648D"; grey <- "#92989F"
fill <- "#D8E5F1"
keys <- c("weight","degree","strength","esp")
# pair 仅指骨干中相连的作者对。第三幅是各合作边权重之和，非论文去重数。
x_titles <- c("Joint papers per pair","Coauthors per author","Total tie weight per author","Shared coauthors per pair")
y_titles <- c("Share of ties","Share of authors","Share of authors","Share of ties")
# 各面板的加号尾组不与前面取值连接。
marks <- list(c(1,3,5,7,9,11,13,15,17,20),c(1,3,5,7,9,11,13,15),
              c(1,4,8,12,16,20,25),0:10)
pt <- function(x)unit(x/72,"inches")
yy <- function(y)unit(1,"npc")-pt(y)
tx <- function(x,y,s,size=6.5,col=ink,bold=FALSE,h=.5,rot=0){
  grid.text(s,pt(x),yy(y),hjust=h,vjust=.5,rot=rot,
            gp=gpar(col=col,fontsize=size,fontfamily=font,fontface=if(bold)"bold" else "plain"))
}
seg <- function(x,y,u,v,col=edge,width=.55,style=1){
  grid.segments(pt(x),yy(y),pt(u),yy(v),gp=gpar(col=col,lwd=width,lty=style,lineend="butt"))
}
line <- function(x,y,col=ink,width=.92,style=1){
  grid.lines(pt(x),yy(y),gp=gpar(col=col,lwd=width,lty=style,linejoin="round",lineend="round"))
}
rect <- function(x1,y1,x2,y2,fill=NA,stroke=NA,width=.5){
  grid.rect(pt(x1),yy(y1),width=pt(x2-x1),height=pt(y2-y1),just=c("left","top"),
            gp=gpar(fill=fill,col=stroke,lwd=width))
}
dot <- function(x,y,r,fill,stroke=NA,width=.55){
  if(length(x))grid.circle(pt(x),yy(y),r=pt(r),gp=gpar(col=stroke,fill=fill,lwd=width))
}

# 按实际网络分母分别计算；0 个共同伙伴的正边照常计入。
extract_panel <- function(key){
  tab <- tb[tb$panel==key & tb$fit=="Primary",]
  lab <- tab$category
  k <- as.integer(sub("[+]","",lab))
  mat <- db$counts[[key]][db$group%in%c("Observed","Primary"),,drop=FALSE]
  vals <- as.integer(colnames(mat))
  raw <- cbind(mat[,vals%in%head(k,-1L),drop=FALSE],rowSums(mat[,vals>=tail(k,1),drop=FALSE]))
  stopifnot(nrow(raw)==1001L,all(rowSums(raw)==rowSums(mat)))
  props <- raw/rowSums(mat)
  obs <- props[1,]
  sim <- props[-1,,drop=FALSE]
  mu <- colMeans(sim); sig <- apply(sim,2,sd)
  stopifnot(all(sig>0),max(abs(obs*100-tab$observed_pct))<1e-8,
            max(abs(mu*100-tab$mean_pct))<1e-8)
  pct <- (100*raw/rowSums(mat))[-1,,drop=FALSE]
  boxes <- t(apply(pct,2,function(u)boxplot.stats(u,do.conf=FALSE)$stats))
  q <- t(apply(pct,2,quantile,c(.025,.975),type=7,names=FALSE))
  saved <- as.matrix(tab[,c("lower_whisker","lower_hinge","median","upper_hinge","upper_whisker")])
  stopifnot(max(abs(boxes-saved))<1e-8,max(abs(q-as.matrix(tab[,c("p025","p975")])))<1e-8)
  # 先计算分位数及铰链，再对每个整数类别做相同的线性变换。
  z <- function(y)(y-mu)/sig
  list(k=k,labels=lab,obs=z(obs),avg=z(colMeans(sim)),box=z(boxes/100),bound=z(q/100))
}
dat <- lapply(keys,extract_panel)
# 蓝色菱形表示模拟均值（标准化视图为零），橙色点与实线表示观测网络。
diamond <- function(x,y,r){
  xx <- as.vector(rbind(x-r,x,x+r,x))
  ya <- as.vector(rbind(y,y-r,y,y+r))
  grid.polygon(pt(xx),yy(ya),id=rep(seq_along(x),each=4),
               gp=gpar(fill=blue,col=blue_rim,lwd=.45,linejoin="mitre"))
}
# 标准矩形箱：上下边对应两个铰链，横线为中位数，图例与正文共用。
box_body <- function(x,hi,mid,lo,hw){
  stopifnot(all(hi<=mid),all(mid<=lo))
  rect(x-hw,hi,x+hw,lo,fill,edge,.49)
  seg(x-hw,mid,x+hw,mid,edge,.5)
}
# 分位点必须在箱线之后绘制，纯白填充遮住正下方的虚线须。
interval_dot <- function(x,y,r=interval_radius)dot(x,y,r,"#FFFFFF","#798088",interval_width)
# 折线无描边，最后画不透明白心圆，遮住圆内的连线及底层箱须。图例共用这一标记。
measure <- function(x,y)line(x,y,orange,obs_width)
observed_dot <- function(x,y){
  radius <- obs_radius
  ring <- obs_ring
  dot(x,y,radius,"#FFFFFF",orange,ring)
}
draw_panel <- function(i){
  a <- dat[[i]]
  levels <- c(-4,-2,0,2,4)
  ticks <- c("−4","−2","0","2","4")
  yr <- c(-4.5,5)
  ytitle <- paste0(y_titles[i]," (z-score)")
  l <- left[(i-1)%%2+1]; r <- l+pw
  t <- top[(i-1)%/%2+1]; b <- t+ph
  n <- length(a$k); each <- seq_len(n-1L)
  # 统一四框的物理尺寸；箱体、观测点和区间上、下边界均共用横坐标。
  x <- c(seq(l+4.5,r-12.8,length.out=n-1L),r-4.45)
  hw <- min(3.12,min(diff(x))*.39)
  fy <- function(v)t+(yr[2]-v)/diff(yr)*ph
  shown <- c(a$box,a$bound,a$obs,a$avg)
  stopifnot(all(is.finite(shown)),min(shown)>yr[1],max(shown)<yr[2])
  tx(l-tag_shift,t-tag_lift,sprintf("(%s)",letters[i]),6.65,bold=TRUE,h=0)
  rect(l,t,r,b,stroke=ink,width=.63)
  seg(l-1.6,fy(levels),l,fy(levels),ink,.5)
  tx(l-2.45,fy(levels),ticks,5.05,ink,h=1)
  tx(l-14.6,(t+b)/2,ytitle,5.65,rot=90)
  seg(x,b,x,b+1.75,ink,.47)
  show <- match(marks[[i]],a$k)
  tx(x[show],b+5.35,a$labels[show],5)
  tx((l+r)/2,b+12.35,x_titles[i],5.95)
  # 浅灰上下包络：首次拟合逐点等尾 95% 区间；不改原有项目的 99% GOF 核验。
  for(col in 1:2){
    y <- fy(a$bound[,col])
    line(x[each],y[each],grey,.7)
  }
  # 虚线须、蓝灰色单箱和中位数；同参考图不另叠加须外离群点。
  box <- fy(a$box)
  seg(x,box[,1],x,box[,5],edge,.48,"32")
  for(col in c(1,5))seg(x-hw*.66,box[,col],x+hw*.66,box[,col],edge,.58)
  box_body(x,box[,4],box[,3],box[,2],hw)
  # 灰线空心点盖住箱须；在占比视图中相近标记略缩小，避免遮住观测曲线。
  for(col in 1:2)interval_dot(x,fy(a$bound[,col]),interval_radius)
  diamond(x,fy(a$avg),min(1.13,hw*.75))
  measure(x[each],fy(a$obs[each]))
  observed_dot(x,fy(a$obs))
}
draw <- function(){
  grid.newpage()
  for(i in 1:4)draw_panel(i)
  # 图例只解释编码，不作子图标题或面板目录。
  y <- H-5.5
  seg(19,y-3.5,19,y+3.5,edge,.5)
  box_body(19,y-2.15,y,y+2.15,3)
  diamond(19,y,1.0)
  tx(25,y,"Simulated",6.1,h=0)
  measure(c(87,99),c(y,y))
  observed_dot(93,y)
  tx(102.5,y,"Observed",6.1,h=0)
  seg(157,y,169,y,grey,.78)
  interval_dot(163,y,.8)
  tx(172.5,y,"95% simulation interval",6.1,h=0)
}

export_s3 <- function(){
  ragg::agg_jpeg(file.path(out,"figure_s3.jpg"),width=W/72,height=H/72,
                 units="in",res=DPI,quality=100,background="white")
  on.exit(dev.off())
  draw()
}
export_s3()
