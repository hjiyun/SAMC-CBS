file_mad <- "C:/Users/julie/Desktop/SAMC/expr_MAD_filtered.csv"

expr_mad <- read.csv(file_mad, row.names = 1, check.names = FALSE)
cat("[1] MAD 필터링 후 유전자 수:", nrow(expr_mad), "\n")

###############################################################
# 0) 전제: expr_mad (gene × sample) 가 이미 존재한다고 가정
#    예: expr_mad <- expr_mad_filtered (MAD 필터 후)
###############################################################

# 1) X 준비: sample × gene, 표준화
X <- t(expr_mad)          # sample × gene
X <- scale(X)             # 각 gene (열) 표준화

n <- nrow(X)
p <- ncol(X)
cat("샘플 수 n =", n, ", 변수 수 p =", p, "\n")

###############################################################
# 2) gene-gene 상관행렬 및 클러스터링
###############################################################
cat("gene-gene 상관행렬 계산 중...\n")
cor_all <- cor(X)   # p × p

# 거리 = 1 - |cor|
dist_cor <- as.dist(1 - abs(cor_all))
cat("계층적 클러스터링(hclust)...\n")
hc <- hclust(dist_cor, method = "ward.D2")

# 클러스터 개수 K는 대략 20개 정도 (필요하면 바꿀 수 있음)
K <- 20
cluster <- cutree(hc, k = K)

cluster_size <- table(cluster)
cat("\n[클러스터별 변수 수]\n")
print(cluster_size)

###############################################################
# 3) 각 클러스터의 내부 평균 절대 상관도 계산
###############################################################
cluster_ids <- as.integer(names(cluster_size))

cluster_mean_abs_cor <- sapply(cluster_ids, function(cl) {
  idx <- which(cluster == cl)
  if (length(idx) < 2) return(NA_real_)
  cmat <- abs(cor_all[idx, idx])
  mean(cmat[upper.tri(cmat)])
})

summary_df <- data.frame(
  cluster = cluster_ids,
  size = as.numeric(cluster_size),
  mean_abs_cor = cluster_mean_abs_cor
)

cat("\n[클러스터 요약]\n")
print(summary_df[order(-summary_df$mean_abs_cor), ])

###############################################################
# 4) true 50개를 뽑을 "가장 cohesive한 클러스터" 선택
#    - mean_abs_cor가 크고
#    - size >= 50 인 것 중에서 최고 선택
###############################################################
cand_clusters <- subset(summary_df, size >= 50 & !is.na(mean_abs_cor))

if (nrow(cand_clusters) == 0) {
  stop("size >= 50인 클러스터가 없습니다. K를 늘리거나 p를 줄여야 합니다.")
}

# 평균 절대 상관이 가장 높은 클러스터 선택
best_cl <- cand_clusters$cluster[which.max(cand_clusters$mean_abs_cor)]
cat("\n선택된 클러스터 ID:", best_cl, "\n")

block_idx <- which(cluster == best_cl)   # 이 클러스터에 속한 변수 인덱스
cat("이 클러스터 변수 수:", length(block_idx), "\n")

# 이 클러스터 내부 상관도 확인
cm_block <- cor_all[block_idx, block_idx]
block_cor_vals <- cm_block[upper.tri(cm_block)]
cat("\n선택된 클러스터 내부 상관 요약:\n")
print(summary(block_cor_vals))

###############################################################
# 5) 블록 내부에서 "중심부 50개" 선택
#    - 각 변수의 '연결 강도' = abs(cor) 합 (strength)
###############################################################
W_block <- abs(cm_block)
diag(W_block) <- 0
strengths <- rowSums(W_block)

# strength가 큰 상위 50개 → block 중심부 true 변수
top_k <- 50
if (length(block_idx) < top_k) {
  stop("선택한 클러스터 크기가 50보다 작습니다. 다른 클러스터를 사용해야 합니다.")
}

top50_in_block <- order(strengths, decreasing = TRUE)[1:top_k]
true_idx <- block_idx[top50_in_block]   # 1-based index (R 기준)

cat("\n선택된 true 변수 50개 인덱스 예시:\n")
print(head(true_idx))

###############################################################
# 6) beta 생성 (true 50개에만 큰 효과 부여)
###############################################################
set.seed(123)
beta <- rep(0, p)
beta[true_idx] <- runif(top_k, 1.5, 3.0)   # 신호 크기: 4~7

###############################################################
# 7) Gaussian y 생성: y = Xβ + ε,  ε ~ N(0, σ^2)
###############################################################
sigma <- 3.0   # 필요시 2.0~5.0 사이에서 조정 가능

eta <- as.numeric(X %*% beta)
set.seed(123)
y <- eta + rnorm(n, mean = 0, sd = sigma)

cat("\n[y ~ X_true 상관 요약]\n")
cor_Xy_true <- cor(X[, true_idx], y)
print(summary(cor_Xy_true))

###############################################################
# 8) 파일로 저장 (CBS, SAM, LASSO, Elastic Net에서 공통 사용)
###############################################################
write.table(X,
            "X.txt",
            row.names = FALSE,
            col.names = FALSE)

write.table(y,
            "y.txt",
            row.names = FALSE,
            col.names = FALSE)

write.table(true_idx,
            "true_signal_indices.txt",
            row.names = FALSE,
            col.names = FALSE)


########################################################
cat("X dim:", dim(X), "\n")
cat("y length:", length(y), "\n")
cat("true_idx length:", length(true_idx), "\n\n")
evaluate_model <- function(cv_fit, X, y, true_idx,
                           lambda_type = c("lambda.min", "lambda.1se")) {
  lambda_type <- match.arg(lambda_type)
  
  cf <- coef(cv_fit, s = lambda_type)[-1]  # intercept 제거
  selected <- which(cf != 0)
  
  TP <- intersect(selected, true_idx)
  FP <- setdiff(selected, true_idx)
  
  list(
    lambda_type = lambda_type,
    n_selected  = length(selected),
    TP          = TP,
    FP          = FP
  )
}

print_result <- function(name, res, true_idx) {
  cat("\n============================\n")
  cat("[", name, " -", res$lambda_type, "]\n", sep = "")
  cat("선택 변수 수:", res$n_selected, "\n")
  cat("TP:", length(res$TP), "/", length(true_idx), "\n")
  cat("FP:", length(res$FP), "\n")
  cat("TP index (앞 20개):\n")
  print(head(sort(res$TP), 20))
}

###############################################################
# 3) LASSO (alpha = 1)
###############################################################
set.seed(123)
cv_lasso <- cv.glmnet(
  X, y,
  family = "gaussian",
  alpha = 1,
  standardize = FALSE,   # X는 이미 scale() 적용됨
  nfolds = 10
)

cat("LASSO: lambda.min =", cv_lasso$lambda.min, 
    ", lambda.1se =", cv_lasso$lambda.1se, "\n")

res_lasso_min  <- evaluate_model(cv_lasso, X, y, true_idx, "lambda.min")
res_lasso_1se  <- evaluate_model(cv_lasso, X, y, true_idx, "lambda.1se")

print_result("LASSO", res_lasso_min, true_idx)
print_result("LASSO", res_lasso_1se, true_idx)

###############################################################
# 4) Elastic Net (여러 alpha 실험: 0.3, 0.5, 0.8)
###############################################################
alphas <- c(0.3, 0.5, 0.8)
en_results <- list()

for (a in alphas) {
  set.seed(123)
  cv_en <- cv.glmnet(
    X, y,
    family = "gaussian",
    alpha = a,
    standardize = FALSE,
    nfolds = 10
  )
  
  cat("\nElastic Net (alpha =", a, 
      "): lambda.min =", cv_en$lambda.min,
      ", lambda.1se =", cv_en$lambda.1se, "\n")
  
  res_min <- evaluate_model(cv_en, X, y, true_idx, "lambda.min")
  res_1se <- evaluate_model(cv_en, X, y, true_idx, "lambda.1se")
  
  print_result(paste0("Elastic(alpha=", a, ")"), res_min, true_idx)
  print_result(paste0("Elastic(alpha=", a, ")"), res_1se, true_idx)
  
  en_results[[paste0("alpha_", a, "_min")]] <- res_min
  en_results[[paste0("alpha_", a, "_1se")]] <- res_1se
}





##########################################################
set.seed(123)
beta <- rep(0, p)
beta[true_idx] <- runif(length(true_idx), 3.5, 6.0)

eta <- X %*% beta

# 평균값이 0.5가 되도록 b0 조정
target_ratio <- 0.5
find_b0 <- function(b0){
  mean(1 / (1 + exp(-(eta + b0)))) - target_ratio
}
b0 <- uniroot(find_b0, interval = c(-30, 30))$root

prob <- 1 / (1 + exp(-(eta + b0)))
set.seed(123)
y <- rbinom(n, 1, prob)

cat("y mean:", mean(y), "\n")

# 3) 성능 평가 함수
evaluate_model <- function(cv_fit, X, y, true_idx,
                           lambda_type = c("lambda.min", "lambda.1se")) {
  lambda_type <- match.arg(lambda_type)
  
  cf <- coef(cv_fit, s = lambda_type)[-1]
  selected <- which(cf != 0)
  
  TP <- intersect(selected, true_idx)
  FP <- setdiff(selected, true_idx)
  
  list(
    lambda_type = lambda_type,
    n_selected  = length(selected),
    TP          = TP,
    FP          = FP
  )
}

print_result <- function(name, res, true_idx) {
  cat("\n============================\n")
  cat("[", name, " -", res$lambda_type, "]\n", sep = "")
  cat("선택 변수 수:", res$n_selected, "\n")
  cat("TP:", length(res$TP), "/", length(true_idx), "\n")
  cat("FP:", length(res$FP), "\n")
  cat("TP index (앞 20개):\n")
  print(head(sort(res$TP), 20))
}


# 4) LASSO (logistic)
set.seed(123)
cv_lasso <- cv.glmnet(
  X, y,
  family = "binomial",
  alpha = 1,
  standardize = FALSE,
  nfolds = 10
)

cat("\nLASSO: lambda.min =", cv_lasso$lambda.min,
    ", lambda.1se =", cv_lasso$lambda.1se, "\n")

res_lasso_min <- evaluate_model(cv_lasso, X, y, true_idx, "lambda.min")
res_lasso_1se <- evaluate_model(cv_lasso, X, y, true_idx, "lambda.1se")

print_result("LASSO", res_lasso_min, true_idx)
print_result("LASSO", res_lasso_1se, true_idx)

# 5) Elastic Net (logistic)
alphas <- c(0.3, 0.5, 0.8)
en_results <- list()

for (a in alphas) {
  
  set.seed(123)
  cv_en <- cv.glmnet(
    X, y,
    family = "binomial",
    alpha = a,
    standardize = FALSE,
    nfolds = 10
  )
  
  cat("\nElastic Net (alpha =", a,
      "): lambda.min =", cv_en$lambda.min,
      ", lambda.1se =", cv_en$lambda.1se, "\n")
  
  res_min <- evaluate_model(cv_en, X, y, true_idx, "lambda.min")
  res_1se <- evaluate_model(cv_en, X, y, true_idx, "lambda.1se")
  
  print_result(paste0("Elastic(alpha=", a, ")"), res_min, true_idx)
  print_result(paste0("Elastic(alpha=", a, ")"), res_1se, true_idx)
}


write.table(
  X,
  file = "C:/Users/julie/Desktop/sam/data/X_lo.txt",
  row.names = FALSE,
  col.names = FALSE
)
write.table(
  matrix(y, ncol = 1),
  file = "C:/Users/julie/Desktop/sam/data/y_lo.txt",
  row.names = FALSE,
  col.names = FALSE
)
write.table(
  true_idx,
  file = "C:/Users/julie/Desktop/sam/data/true_signal_indices_lo.txt",
  row.names = FALSE,
  col.names = FALSE
)

X <- read.table("C:/Users/julie/Desktop/sam/data/X_lo.txt")
y <- read.table("C:/Users/julie/Desktop/sam/data/y_lo.txt")

df <- data.frame(X, y = y)

write.csv(
  df,
  file = "C:/Users/julie/Desktop/sam/data/XY_combined.csv",
  row.names = FALSE
)
dim(df)






