file_mad <- "C:/Users/julie/Desktop/SAMC/expr_MAD_filtered.csv"

expr_mad <- read.csv(file_mad, row.names = 1, check.names = FALSE)
cat("[1] MAD 필터링 후 유전자 수:", nrow(expr_mad), "\n")
#################################################### 
### 클러스터링 

# sample × gene
Xmat <- t(expr_mad)

corX <- cor(Xmat)

# 거리 행렬 = 1 - |corr|
dist_cor <- as.dist(1 - abs(corX))

# 계층적 클러스터링
hc <- hclust(dist_cor, method = "ward.D2")

K <- 20
cluster <- cutree(hc, k = K)

cluster_size <- table(cluster)
cat("[클러스터 크기]\n")
print(cluster_size)

#####################################################
## 클러스터링 상관도 계산

cluster_ids <- sort(unique(cluster))

cluster_mean_cor <- sapply(cluster_ids, function(cl_id){
  idx <- which(cluster == cl_id)
  if (length(idx) < 2) return(NA_real_)
  
  cm <- abs(corX[idx, idx])
  mean(cm[upper.tri(cm)])
})

summary_df <- data.frame(
  cluster = cluster_ids,
  size = as.numeric(cluster_size),
  mean_abs_cor = cluster_mean_cor
)

cat("[클러스터 요약]\n")
print(summary_df)

#########################################################
## cluster 11 내부 탐색
cluster_id <- 11
idx <- which(cluster == cluster_id)

expr_cl11 <- expr_mad[idx, ]              # gene × sample
cor_cl11 <- cor(t(expr_cl11))

A <- abs(cor_cl11) > 0.8
diag(A) <- FALSE

library(igraph)
g <- graph_from_adjacency_matrix(A, mode="undirected")
comp <- components(g)

cat("[cluster 11 내부 subcluster 크기]\n")
print(table(comp$membership))

big_block <- which(comp$membership == 2)    # 78개
cat("cohesive block 크기 =", length(big_block), "\n")


##########################################################
## True signal 50 
true_idx <- sample(big_block, 50, replace = FALSE)

# sanity check
stopifnot(all(true_idx %in% big_block))

#############################
tbl <- table(comp$membership)
block_id <- as.integer(names(tbl)[tbl == 48])
block_id
block_nodes <- which(comp$membership == block_id)
length(block_nodes)  # 48이어야 함

W <- abs(cor_cl11)[block_nodes, block_nodes, drop=FALSE]
W <- as.matrix(W)
diag(W) <- 0

strengths <- rowSums(W)

top_k <- 45
top_idx_in_block <- order(strengths, decreasing=TRUE)[1:top_k]
true_idx_new <- block_nodes[top_idx_in_block]

true_idx_new
length(true_idx_new)  # 45


#############################

##########################################################
## y생성
# sample × gene
X_std <- scale(t(expr_mad))
p <- ncol(X_std)

beta <- rep(0, p)
beta[true_idx] <- runif(50, 3.5, 5.5)

target_ratio <- 0.5

find_b0 <- function(b0){
  eta <- X_std %*% beta + b0
  mean(1 / (1 + exp(-eta))) - target_ratio
}

b0 <- uniroot(find_b0, interval = c(-20, 20))$root

eta <- X_std %*% beta + b0
prob <- 1 / (1 + exp(-eta))
y <- rbinom(nrow(X_std), 1, prob)

#########################################################
## Lasso
library(glmnet)

X_lasso <- X_std
y_lasso <- y
true_idx_lasso <- true_idx

cv_fit <- cv.glmnet(
  x = X_lasso,
  y = y_lasso,
  family = "binomial",
  alpha = 1,
  standardize = FALSE,
  nfolds = 10
)

cat("lambda.min =", cv_fit$lambda.min, "\n")

coef_min <- coef(cv_fit, s = "lambda.1se")

beta_hat <- as.vector(coef_min)[-1]
selected <- which(beta_hat != 0)

cat("LASSO 선택 변수 수:", length(selected), "\n")

TP <- intersect(selected, true_idx_lasso)
FP <- setdiff(selected, true_idx_lasso)

cat("TP:", length(TP), "/", length(true_idx_lasso), "\n")
cat("FP:", length(FP), "\n")


# elastic net
cv_fit <- cv.glmnet(
  x = X_lasso,
  y = y_lasso,
  family = "binomial",
  alpha = 0.5,   # Elastic Net
  nfolds = 10,
  standardize = FALSE
)


cat("lambda.min =", cv_fit$lambda.min, "\n")

coef_min <- coef(cv_fit, s = "lambda.1se")

beta_hat <- as.vector(coef_min)[-1]
selected <- which(beta_hat != 0)

cat("Elsasic Net 선택 변수 수:", length(selected), "\n")

TP <- intersect(selected, true_idx_lasso)
FP <- setdiff(selected, true_idx_lasso)

cat("TP:", length(TP), "/", length(true_idx_lasso), "\n")
cat("FP:", length(FP), "\n")



##################
## 가우시안 
# 1) X_std: sample × gene (이전에 y 만들 때 쓰던 것과 같아야 합니다)
#    expr_mad에서 만든 것이라면:
# X_model <- t(expr_mad)
# X_std <- scale(X_model)

n <- nrow(X_std)
p <- ncol(X_std)

# 2) true_idx는 이미 있으니 그대로 사용
length(true_idx)   # 예: 45

# 3) beta 다시 생성 (logistic에 쓰던 것 재사용해도 되고, 새로 만들어도 됩니다)
beta <- rep(0, p)
beta[true_idx] <- runif(length(true_idx), 3.0, 6.0)

# 4) Gaussian 노이즈 수준 설정
sigma <- 5.0   # 필요하면 0.5, 2.0 등으로 조정 가능

# 5) 연속형 y 생성: y = Xβ + ε
set.seed(123)
eta <- X_std %*% beta
y_gauss <- as.numeric(eta + rnorm(n, mean = 0, sd = sigma))

cor_true <- cor(X_std[, true_idx], y_gauss)
summary(cor_true)
hist(cor_true, breaks = 20,
     main = "Cor(true X, y)", xlab = "correlation")

# 2) noise 변수와 y의 상관
all_idx <- seq_len(ncol(X_std))
noise_idx <- setdiff(all_idx, true_idx)

cor_noise <- cor(X_std[, noise_idx], y_gauss)
summary(cor_noise)
hist(cor_noise, breaks = 20,
     main = "Cor(noise X, y)", xlab = "correlation")


# 6) 파일로 저장 (기존 y.txt 덮어써도 되고, 새 이름을 써도 됩니다)
write.table(
  y_gauss,
  file = "C:/Users/julie/Desktop/sam/data/y_gauss.txt",
  row.names = FALSE,
  col.names = FALSE,
  quote = FALSE
)



dim(X_std)

X <- X_std   # sample × gene
write.table(
  X,
  file = "C:/Users/julie/Desktop/sam/data/X.txt",
  row.names = FALSE,
  col.names = FALSE
)

write.table(
  matrix(y, ncol = 1),
  file = "C:/Users/julie/Desktop/sam/data/y.txt",
  row.names = FALSE,
  col.names = FALSE
)
write.table(
  true_idx_new,
  file = "C:/Users/julie/Desktop/sam/data/true_signal_indices.txt",
  row.names = FALSE,
  col.names = FALSE
)


