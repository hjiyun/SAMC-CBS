# 1. 데이터 불러오기
file_path <- "C:/Users/julie/Desktop/SAMC/GSE2990_RMA_linear_IQR1.5_r0.5.csv"
expr_pruned_raw <- read.csv(file_path, row.names = 1, check.names = FALSE)
# 2. 시뮬레이션 함수 (유효 변수 선택 로직 수정)
expr_pruned <- t(expr_pruned_raw)
# ------------------------

cat("데이터 전치 완료. 수정된 X 차원 (n, p):", dim(expr_pruned), "\n")


# 2. 시뮬레이션 함수 (변경 없음)
simulate_binomial_data <- function(
    X,
    true_p = 50,
    num_partitions = 10,
    target_ratio = 0.5,
    beta_sd = 0.5,
    seed = 1
){
  set.seed(seed)
  n <- nrow(X)  # 이제 n = 189
  p <- ncol(X)  # 이제 p = 2940
  
  cat(sprintf("[시뮬레이션 시작] n=%d (샘플), p=%d (유전자)\n", n, p))
  
  Xs <- scale(X)
  
  # [파티션 기반 유효 변수 샘플링]
  base_samples <- floor(true_p / num_partitions)
  remainder <- true_p %% num_partitions
  samples_per_partition <- rep(base_samples, num_partitions)
  if (remainder > 0) {
    samples_per_partition[1:remainder] <- samples_per_partition[1:remainder] + 1
  }
  all_indices <- 1:p
  partition_groups <- cut(all_indices, breaks = num_partitions, labels = FALSE)
  indices_by_partition <- split(all_indices, partition_groups)
  
  selected_indices_list <- mapply(
    FUN = function(part_idx, n_sample) {
      if(length(part_idx) == 0 || n_sample == 0) return(integer(0))
      if(length(part_idx) < n_sample) return(part_idx)
      sample(part_idx, size = n_sample, replace = FALSE)
    },
    indices_by_partition,
    samples_per_partition,
    SIMPLIFY = FALSE
  )
  
  true_idx <- unlist(selected_indices_list) # 1 ~ 2940 사이의 인덱스 50개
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
  
  # (5) y 생성 (n=189 만큼 생성됨)
  eta <- Xs %*% beta + beta0
  prob <- plogis(eta)
  y <- rbinom(n, 1, prob)
  
  list(
    Xs = Xs,
    y = as.factor(y),
    prob = prob,
    beta = beta,
    beta0 = beta0,
    true_idx = true_idx, # 1-based 인덱스
    true_genes = true_genes,
    y_distribution = table(y)
  )
}

# 3. 함수 실행 (beta_sd=0.8, X = 전치된 데이터)
result <- simulate_binomial_data(
  X = expr_pruned,    # <-- 전치된 데이터(189 x 2940) 사용
  true_p = 50,
  num_partitions = 10,
  target_ratio = 0.5,
  beta_sd = 1.5,
  seed = 10
)
# 4. 출력 확인
str(result$y_distribution)
print(result$beta0)

# 5. 라쏘 파이프라인 함수 (변경 없음)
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
  
  pred_test_raw <- predict(cv_lasso, newx = X_test, s = "lambda.min", type = "class")
  pred_test <- as.factor(as.vector(pred_test_raw))
  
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

# 6. 라쏘 실행 및 결과 확인 (변경 없음)
lasso_result <- run_lasso_pipeline(result)


cat("선택된 변수 수:", length(lasso_result$selected), "\n")
cat("TP (진짜 변수):", lasso_result$TP_count, "\n")
cat("FP (가짜 변수):", lasso_result$FP_count, "\n\n")

cat("Accuracy:", lasso_result$accuracy, "\n")
cat("Sensitivity:", lasso_result$sensitivity, "\n")
cat("Specificity:", lasso_result$specificity, "\n\n")

cat("혼동 행렬:\n")
print(lasso_result$confusion)

output_dir <- "C:/Users/julie/Desktop/sam/data"

###############################################
output_dir <- "C:/Users/julie/Desktop/sam/data"
# 디렉터리가 없으면 생성
if (!dir.exists(output_dir)) {
  dir.create(output_dir, recursive = TRUE)
}

# 6-2. 저장할 객체 준비
# X: 시뮬레이션에 사용된 표준화된 X 매트릭스 (result$Xs)
X_to_save <- result$Xs

# y: 0/1 (factor를 numeric으로 변환)
# result$y는 "0", "1" 레벨을 가진 factor이므로, numeric 0, 1로 변환
y_to_save <- as.numeric(as.character(result$y))

# true_idx: 1-based 인덱스 (Python에서 1을 뺄 것임)
true_idx_to_save <- result$true_idx

# 6-3. 파일로 저장 (np.loadtxt가 읽을 수 있도록)
# sep=" " (공백 분리), row/col 이름 없음

cat("\n--- Python용 데이터 파일 저장 시작 ---\n")

# X1.txt
write.table(X_to_save,
            file = file.path(output_dir, "X1.txt"),
            sep = " ",
            row.names = FALSE,
            col.names = FALSE)

# y1.txt
write.table(y_to_save,
            file = file.path(output_dir, "y1.txt"),
            sep = " ",
            row.names = FALSE,
            col.names = FALSE)

# true_signal_indices1.txt
write.table(true_idx_to_save,
            file = file.path(output_dir, "true_signal_indices1.txt"),
            sep = " ",
            row.names = FALSE,
            col.names = FALSE)

cat("파일 저장 완료:\n")
cat(file.path(output_dir, "X1.txt"), "\n")
cat(file.path(output_dir, "y1.txt"), "\n")
cat(file.path(output_dir, "true_signal_indices1.txt"), "\n")