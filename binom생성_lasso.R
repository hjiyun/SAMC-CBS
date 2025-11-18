# 1. 데이터 불러오기
file_path <- "C:/Users/julie/Desktop/SAMC/GSE2990_RMA_linear_IQR1.5_r0.5.csv"
expr_pruned <- read.csv(file_path, row.names = 1, check.names = FALSE)
dim(expr_pruned)
# 2. 시뮬레이션 함수 그대로 유지

simulate_binomial_data <- function(
    X,                       # 입력 유전자 행렬
    true_p = 50,
    target_ratio = 0.5,
    beta_sd = 0.5,
    seed = 1
){
  set.seed(seed)
  
  n <- nrow(X)
  p <- ncol(X)
  
  # (1) X 표준화
  Xs <- scale(X)
  
  # (2) 진짜 변수 선택
  true_idx <- sample(1:p, true_p, replace = FALSE)
  true_genes <- colnames(Xs)[true_idx]
  
  # (3) beta 생성
  beta <- rep(0, p)
  beta[true_idx] <- rnorm(true_p, mean = 0, sd = beta_sd)
  
  # (4) intercept 자동 조정
  find_intercept <- function(b0){
    eta <- Xs %*% beta + b0
    mean(plogis(eta)) - target_ratio
  }
  
  beta0 <- uniroot(find_intercept, interval = c(-20, 20))$root
  
  # (5) eta, prob, y 생성
  eta <- Xs %*% beta + beta0
  prob <- plogis(eta)
  y <- rbinom(n, 1, prob)
  
  list(
    Xs = Xs,
    y = as.factor(y),
    prob = prob,
    eta = eta,
    beta = beta,
    beta0 = beta0,
    true_idx = true_idx,
    true_genes = true_genes,
    y_distribution = table(y)
  )
}

# 3. 함수 실행 (이제 X=expr_pruned 로 넣어야 함)
result <- simulate_binomial_data(
  X = expr_pruned,      
  true_p = 50,
  target_ratio = 0.5,
  beta_sd = 1.0,
  seed = 10
)

# 4. 출력 확인
str(result$y_distribution)
print(result$beta0)



run_lasso_pipeline <- function(sim_result, seed = 123){
  library(caret)
  library(glmnet)
  
  X_all <- sim_result$Xs
  y_all <- sim_result$y
  true_genes <- sim_result$true_genes
  
  set.seed(seed)
  
  train_idx <- createDataPartition(y_all, p = 0.7, list = FALSE)
  
  X_train <- X_all[train_idx, ]
  X_test  <- X_all[-train_idx, ]
  
  y_train <- y_all[train_idx]
  y_test  <- y_all[-train_idx]
  
  cv_lasso <- cv.glmnet(
    x = X_train,
    y = y_train,
    alpha = 1,
    family = "binomial",
    nfolds = 10,
    standardize = FALSE
  )
  
  coef_min <- coef(cv_lasso, s = "lambda.min")
  selected <- rownames(coef_min)[coef_min[, 1] != 0]
  selected <- setdiff(selected, "(Intercept)")
  
  TP_genes <- intersect(selected, true_genes)
  FP_genes <- setdiff(selected, true_genes)
  
  # ----------- 핵심 수정 -----------
  pred_test_raw <- predict(cv_lasso, newx = X_test, s = "lambda.min", type = "class")
  pred_test <- as.factor(as.vector(pred_test_raw))
  # ---------------------------------
  
  cm <- confusionMatrix(pred_test, y_test)
  
  list(
    selected = selected,
    TP = TP_genes,
    FP = FP_genes,
    TP_count = length(TP_genes),
    FP_count = length(FP_genes),
    accuracy = cm$overall["Accuracy"],
    sensitivity = cm$byClass["Sensitivity"],
    specificity = cm$byClass["Specificity"],
    confusion = cm$table
  )
}

lasso_result <- run_lasso_pipeline(result)


cat("선택된 변수 수:", length(lasso_result$selected), "\n")
cat("TP (진짜 변수):", lasso_result$TP_count, "\n")
cat("FP (가짜 변수):", lasso_result$FP_count, "\n\n")

cat("Accuracy:", lasso_result$accuracy, "\n")
cat("Sensitivity:", lasso_result$sensitivity, "\n")
cat("Specificity:", lasso_result$specificity, "\n\n")

cat("혼동 행렬:\n")
print(lasso_result$confusion)

cat("\nTP genes:\n")
print(lasso_result$TP)

cat("\nFP genes:\n")
print(lasso_result$FP)

result$beta[result$true_idx]


