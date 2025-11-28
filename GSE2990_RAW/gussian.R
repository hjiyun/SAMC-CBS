###############################################################
# 1) X 준비: gene × sample → sample × gene (표준화)
###############################################################
X <- t(expr_mad)              # sample × gene
X <- scale(X)                 # 각 gene 표준화

n <- nrow(X)
p <- ncol(X)

###############################################################
# 2) true signal 50개 선택 (무작위)
###############################################################
set.seed(123)
true_idx <- sample(1:p, 50, replace = FALSE)

###############################################################
# 3) beta 생성 (강한 신호)
###############################################################
# β 50개만 non-zero, 나머지는 0
beta <- rep(0, p)
beta[true_idx] <- runif(50, 4, 7)   # 신호 크기: 3~5 (충분히 강함)

###############################################################
# 4) y 생성
#    y = Xβ + noise
#    sigma 값으로 noise 조정 가능 (sigma↓ → TP↑, FP↓)
###############################################################
sigma <- 4.0   # 필요하면 0.5, 0.3 등으로 조정

eta <- X %*% beta
y_cont <- as.numeric( eta + rnorm(n, mean = 0, sd = sigma) )

###############################################################
# 5) 로지스틱 y 필요할 때 (이진)
###############################################################
# 비율 0.5가 되도록 절편 보정
find_b0 <- function(b0){
  mean( 1/(1 + exp(-(eta + b0))) ) - 0.5
}

b0 <- uniroot(find_b0, interval = c(-20, 20))$root

prob <- 1/(1 + exp(-(eta + b0)))
y_bin <- rbinom(n, 1, prob)

###############################################################
# 6) 저장
###############################################################
write.table(X, "X.txt", row.names = FALSE, col.names = FALSE)
write.table(y_bin, "y.txt", row.names = FALSE, col.names = FALSE)
write.table(true_idx, "true_signal_indices.txt",
            row.names = FALSE, col.names = FALSE)


###############################################################
###############################################################
X <- t(expr_mad)          # sample × gene
X <- scale(X)             # 각 변수 표준화

n <- nrow(X)
p <- ncol(X)

###############################################################
# 2) true signal 50개 선택
###############################################################
set.seed(123)
true_idx <- sample(1:p, 50, replace = FALSE)

###############################################################
# 3) beta 생성 (신호는 강하게, noise는 0)
###############################################################
beta <- rep(0, p)
beta[true_idx] <- runif(50, 4.0, 7.0)   # 신호 50개 효과 크기

###############################################################
# 4) Gaussian y 생성
#    y = Xβ + ε,  ε ~ N(0, σ²)
###############################################################
sigma <- 3.0     # 필요하면 2.0~5.0 범위에서 조정

eta <- X %*% beta
y <- as.numeric( eta + rnorm(n, mean = 0, sd = sigma) )

cv_fit <- cv.glmnet(
  X, y,
  family = "gaussian",    # Gaussian y일 때 맞는 설정
  alpha = 1,              # LASSO
  standardize = FALSE,    # 이미 X는 scale() 되어 있으므로 반드시 FALSE
  nfolds = 10
)

cat("lambda.min =", cv_fit$lambda.min, "\n")

###############################################################
# 3) 선택된 변수 계산
###############################################################
coef_min <- coef(cv_fit, s = "lambda.1se")[-1]   # intercept 제외
selected <- which(coef_min != 0)

cat("LASSO 선택 변수 수:", length(selected), "\n")

###############################################################
# 4) TP / FP 계산
###############################################################
TP <- intersect(selected, true_idx)
FP <- setdiff(selected, true_idx)

cat("TP:", length(TP), "/", length(true_idx), "\n")
cat("FP:", length(FP), "\n")

###############################################################
# 5) elastic net
###############################################################
alpha_val <- 0.5

cv_fit_en <- cv.glmnet(
  X, y,
  family = "gaussian",
  alpha = alpha_val,
  standardize = FALSE,     # 이미 scale(X) 적용됨
  nfolds = 10
)

cat("lambda.min =", cv_fit_en$lambda.min, "\n")

###############################################################
# 3) 선택된 변수 계산
###############################################################
coef_min <- coef(cv_fit_en, s = "lambda.min")[-1]  # intercept 제외
selected <- which(coef_min != 0)

cat("Elastic Net 선택 변수 수:", length(selected), "\n")

###############################################################
# 4) TP / FP 계산
###############################################################
TP <- intersect(selected, true_idx)
FP <- setdiff(selected, true_idx)

cat("TP:", length(TP), "/", length(true_idx), "\n")
cat("FP:", length(FP), "\n")

###############################################################
# 5) 인덱스 출력
###############################################################
cat("\nTP index:\n")
print(sort(TP))

cat("\nFP index:\n")
print(sort(FP))


write.table(X, "C:/Users/julie/Desktop/sam/data/X_g.txt", row.names = FALSE, col.names = FALSE)
write.table(y, "C:/Users/julie/Desktop/sam/data/y_g.txt", row.names = FALSE, col.names = FALSE)
write.table(true_idx, "C:/Users/julie/Desktop/sam/data/true_signal_indices_g.txt",
            row.names = FALSE, col.names = FALSE)

##########
X_true <- X[, true_idx]     # sample × 50
cor_true_block <- cor(X_true)

summary(as.vector(cor_true_block[upper.tri(cor_true_block)]))
hist(cor_true_block[upper.tri(cor_true_block)],
     breaks = 30,
     main="Correlation among TRUE variables",
     xlab="cor(true X_i , true X_j)")

cor_Xy_true <- cor(X[, true_idx], y)
summary(cor_Xy_true)
hist(cor_Xy_true,
     breaks = 30,
     main="Correlation TRUE X vs y",
     xlab="cor(X_j , y)")
