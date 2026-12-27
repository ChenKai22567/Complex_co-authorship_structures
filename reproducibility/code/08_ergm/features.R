# 从无姓名、无正文的派生数据重建七个特征。拟合读取高精度冻结矩阵。
# 不直接使用合作边上的变量替代全体潜在作者对，也不把未入骨干等同于从未合作。
# 从 dgRMatrix 的一行提取稀疏索引和值；索引转换为 R 的 1 基格式。
sparse_row_values <- function(matrix_r, row) {
  start <- matrix_r@p[[row]] + 1L
  end <- matrix_r@p[[row + 1L]]
  if (end < start) return(list(index = integer(), value = numeric()))
  positions <- start:end
  list(index = matrix_r@j[positions] + 1L, value = matrix_r@x[positions])
}

# 从作者总计数中减去焦点共同论文计数；理论上 common 必为 author 的子集。
sparse_subtract <- function(author_row, common_row, tolerance = 1e-12) {
  if (!length(author_row$index)) return(author_row)
  value <- author_row$value
  if (length(common_row$index)) {
    position <- match(common_row$index, author_row$index)
    valid <- !is.na(position)
    value[position[valid]] <- value[position[valid]] - common_row$value[valid]
  }
  keep <- value > tolerance
  list(index = author_row$index[keep], value = value[keep])
}

# 对原始词频使用 1+log(tf)，再乘论文语料 IDF，返回单位化前向量。
tfidf_from_sparse_counts <- function(row, idf) {
  if (!length(row$index)) return(row)
  list(index = row$index, value = (1 + log(row$value)) * idf[row$index])
}

# 两个稀疏向量的余弦；任一零向量时返回 NA，后续统一均值填补，不加缺失项。
sparse_cosine <- function(a, b) {
  if (!length(a$index) || !length(b$index)) return(NA_real_)
  norm_a <- sqrt(sum(a$value^2))
  norm_b <- sqrt(sum(b$value^2))
  if (!is.finite(norm_a) || !is.finite(norm_b) || norm_a <= 0 || norm_b <= 0) return(NA_real_)
  common <- intersect(a$index, b$index)
  if (!length(common)) return(0)
  numerator <- sum(a$value[match(common, a$index)] * b$value[match(common, b$index)])
  max(0, min(1, numerator / (norm_a * norm_b)))
}

rebuild <- function(){
  stopifnot(requireNamespace("Matrix",quietly=TRUE))
  input <- function(x)fread(file.path(data_dir,paste0(x,".csv")))
  v <- input("vertices")
  ctx <- input("context")
  ap <- input("authorship")
  ca <- input("categories")
  n <- nrow(v)
  stopifnot(n==1632L,all(v$i==seq_len(n)),!anyDuplicated(v$context),nrow(ctx)==58105L,
            all(ctx$last>=ctx$first),all(ctx$newman>0),!anyDuplicated(ap,by=c("i","p")))
  # 一篇论文中去重后的整个分类集合是一个组合，与标签次序无关。
  sig <- ca[,.(profile=paste(sort(unique(cat)),collapse=":")),keyby=p]
  stopifnot(nrow(sig)==7505L,all(sig$p==seq_len(7505)),uniqueN(sig$profile)==19L)
  ap[,lead:=first|corresponding|solo]
  ap[,profile:=sig$profile[p]]
  node <- ap[,.(total=.N,score=sum(impact),led=sum(lead),q=uniqueN(profile)),keyby=i]
  # 利用同文的两端构造全部有过合著的作者对；只保留一个方向。
  pair <- merge(ap[,.(p,i)],ap[,.(p,j=i)],by="p",allow.cartesian=TRUE)[i<j]
  pair <- pair[,.(shared=list(p)),keyby=.(i,j)]
  ix <- as.matrix(pair[,.(i,j)])
  rows <- dyad(ix)
  match_obs <- match(dyad(z$e),rows)
  stopifnot(!anyNA(match_obs),all(lengths(pair$shared)[match_obs]==z$y))
  # 节点变量生成全部作者对；只有确有共同论文的作者对需要单独修正。
  upper <- upper.tri(matrix(FALSE,n,n))
  avg <- function(a)outer(a,a,"+")[upper]/2
  gap <- abs(outer(node$score/node$total,node$score/node$total,"-"))[upper]
  logit <- function(led,total)qlogis((led+.5)/(total+1))
  leadshare <- avg(logit(node$led,node$total))
  breadth <- avg(log(node$q))
  # 先逐篇聚合原始词频，再按作者计算非线性 TF；IDF 在固定的论文语料上计算。
  tokens <- readRDS(file.path(data_dir,"token_counts.rds"))
  vocab <- input("vocabulary")
  stopifnot(identical(dim(tokens),c(7505L,8690L)),all(vocab$term_index==seq_len(ncol(tokens))),
            all(Matrix::colSums(tokens>0)==vocab$document_frequency))
  idf <- log((nrow(tokens)+1)/(vocab$document_frequency+1))+1
  inc <- Matrix::sparseMatrix(i=ap$i,j=ap$p,x=1,dims=c(n,nrow(tokens)))
  totals <- inc %*% tokens
  sublinear <- methods::as(totals,"dgCMatrix")
  sublinear@x <- (1+log(sublinear@x))*rep(idf,diff(sublinear@p))
  norm <- sqrt(Matrix::rowSums(sublinear^2))
  normalized <- Matrix::Diagonal(x=ifelse(norm>0,1/norm,0)) %*% sublinear
  sim <- as.matrix(Matrix::tcrossprod(normalized))
  sim[norm==0,] <- sim[,norm==0] <- NA_real_
  sim <- pmax(pmin(sim[upper],1),0)
  cmat <- Matrix::sparseMatrix(i=rep(seq_len(nrow(pair)),lengths(pair$shared)),
                               j=unlist(pair$shared),x=1,dims=c(nrow(pair),nrow(tokens)))
  common <- methods::as(cmat %*% tokens,"RsparseMatrix")
  author <- methods::as(totals,"RsparseMatrix")
  tf <- lapply(seq_len(n),function(i)sparse_row_values(author,i))
  pub <- split(seq_len(nrow(ap)),factor(ap$i,levels=seq_len(n)))
  # 对每一对删除相同的一批共同论文，重算影响力、类目组合、贡献与文本相似度。
  for(k in seq_len(nrow(pair))){
    both <- pair$shared[[k]]
    removed <- sparse_row_values(common,k)
    endpoint <- function(i){
      r <- pub[[i]]
      r <- r[!ap$p[r]%in%both]
      list(impact=if(length(r))mean(ap$impact[r]) else .5,
           prof=if(length(r))log(length(unique(ap$profile[r]))) else NA_real_,
           lead=logit(sum(ap$lead[r]),length(r)),
           tfidf=tfidf_from_sparse_counts(sparse_subtract(tf[[i]],removed),idf))
    }
    a <- endpoint(ix[k,1]); b <- endpoint(ix[k,2])
    gap[rows[k]] <- abs(a$impact-b$impact)
    leadshare[rows[k]] <- (a$lead+b$lead)/2
    breadth[rows[k]] <- (a$prof+b$prof)/2
    sim[rows[k]] <- sparse_cosine(a$tfidf,b$tfidf)
  }
  # 完整网络上求原始结构洞优势。先对可定义的节点标准化，再相加，不做作者对二次标准化。
  g <- igraph::graph_from_edgelist(as.matrix(ctx[,.(u,v)]),directed=FALSE)
  stopifnot(igraph::vcount(g)==17120L,igraph::is_connected(g),igraph::is_simple(g))
  cc <- igraph::constraint(g,nodes=igraph::V(g),weights=ctx$newman)[v$context]
  ok <- igraph::degree(g)[v$context]>=2 & is.finite(cc) & cc>0
  sh <- numeric(n)
  sh[ok] <- as.numeric(scale(-log(cc[ok])))
  # 最长跨度的首尾年均计入；删除的是伙伴而不是年份。并列最长时次大值可等于最大值。
  d <- rbind(ctx[,.(a=u,b=v,span=last-first+1)],ctx[,.(a=v,b=u,span=last-first+1)])
  d[,i:=match(a,v$context)]
  top <- d[!is.na(i)][order(i,-span,b),.(partner=b[1],maxspan=span[1],
                                       second=if(.N>1)span[2] else 0),by=i]
  stopifnot(all(top$i==seq_len(n)))
  y <- matrix(top$maxspan,n,n)
  partner <- match(top$partner,v$context)
  change <- which(!is.na(partner))
  y[cbind(change,partner[change])] <- top$second[change]
  span <- ((y+t(y))/2)[upper]
  std <- function(x){
    x[is.na(x)] <- mean(x,na.rm=TRUE)
    as.numeric(scale(x))
  }
  X <- cbind(impactgap=std(gap),pubcount=std(avg(log1p(node$total))),
             strhole=outer(sh,sh,"+")[upper],topicsim=std(sim),catbreadth=std(breadth),
             tiespan=std(span),leadshare=std(leadshare))
  delta <- apply(abs(X-z$X),2,max)
  print(delta)
  stopifnot(identical(colnames(X),colnames(z$X)),all(delta<1e-9))
  invisible(X)
}

# 可选：对同一顺序的论文文本向量应用原始分词规则。常规重建从归档词频开始。
tokenize <- function(text_all){
  paper_ids <- seq_along(text_all)
  papers <- data.table(text_all=as.character(text_all))
  stopword_path <- file.path(data_dir,"stopwords_en.txt")
  papers[is.na(text_all), text_all := ""]
  # Unicode 转写与小写化先在论文向量层完成，比逐词调用更快。
  cleaned <- stringi::stri_trans_general(papers$text_all, "Latin-ASCII")
  cleaned <- stringi::stri_trans_tolower(cleaned)
  cleaned <- stringi::stri_replace_all_regex(cleaned, "[^a-z0-9]+", " ")
  token_lists <- stringi::stri_split_regex(cleaned, "\\s+", omit_empty = TRUE)
  token_count <- lengths(token_lists)
  tokens <- data.table::data.table(
    paper_row = rep(seq_along(paper_ids), token_count),
    token = unlist(token_lists, use.names = FALSE)
  )
  stopwords <- unique(tolower(trimws(readLines(stopword_path, warn = FALSE, encoding = "UTF-8"))))
  tokens <- tokens[
    nchar(token) >= 2L &
      !token %in% stopwords & !grepl("^[0-9]+$", token)
  ]
  # 只对不同词形调用 stemmer，再用向量匹配回写，避免对数百万 token 重复计算。
  vocabulary_raw <- unique(tokens$token)
  stemmed <- SnowballC::wordStem(vocabulary_raw, language = "english")
  tokens[, token := stemmed[match(token, vocabulary_raw)]]
  tokens <- tokens[nzchar(token) & !token %in% stopwords]
  counts <- tokens[, .(count = .N), by = .(paper_row, token)]
  document_frequency <- counts[, .(document_frequency = .N), by = token]
  maximum_df <- floor(length(paper_ids) * .80)
  vocabulary <- document_frequency[
    document_frequency >= 2L &
      document_frequency <= maximum_df
  ]
  data.table::setorder(vocabulary, token)
  vocabulary[, term_index := seq_len(.N)]
  counts <- vocabulary[counts, on = "token", nomatch = 0L]
  paper_term <- Matrix::sparseMatrix(
    i = counts$paper_row,
    j = counts$term_index,
    x = counts$count,
    dims = c(length(paper_ids), nrow(vocabulary)),
    dimnames = list(paper_ids, vocabulary$token)
  )
  idf <- log((length(paper_ids) + 1) / (vocabulary$document_frequency + 1)) + 1
  list(paper_term=paper_term,idf=idf,vocabulary=vocabulary)
}
