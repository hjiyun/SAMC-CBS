## 0) 데이터 불러오기 --------------------------------------------------------
file_path <- "C:/Users/julie/Desktop/SAMC/GSE2990_RMA_linear_IQR1.5_r0.6.csv"
################################################################################
expr_pruned <- read.csv(file_path, row.names = 1, check.names = FALSE)  # (genes × samples)
X <- t(as.matrix(expr_pruned))      # (n × p)
n <- nrow(X); p <- ncol(X)
cat("n × p =", n, "×", p, "\n")     # p가 6313인지 확인

# 표준화(모델용이 아님, 'y' 생성의 공정한 가중치 부여 목적)
Xs <- scale(X)

# 1) 신호 50개 선택(데이터는 그대로, 'y' 생성용으로만 선택) -------------
set.seed(1)

cors <- cor(Xs)
diag(cors) <- 0

target_k <- 20
picked <- integer(0)
candidates <- 1:p

while (length(picked) < target_k && length(candidates) > 0) {
  j <- sample(candidates, 1)
  if (length(picked) == 0) {
    picked <- c(picked, j)
  } else {
    if (all(abs(cors[j, picked]) < 0.9)) picked <- c(picked, j)
  }
  if (length(picked) > 0) {
    bad <- unique(unlist(lapply(picked, function(k) which(abs(cors[k, ]) >= 0.9))))
    candidates <- setdiff(candidates, bad)
  }
}
signal_idx <- sort(picked)
signal_genes <- colnames(Xs)[signal_idx]
cat("선택된 신호 수:", length(signal_idx), "\n")
if (length(signal_idx) < target_k) {
  warning(length(signal_idx))
}

## 2) 연속형 y 생성(신호 대 잡음비 높게 설정) ------------------------------
set.seed(2)

beta_true <- numeric(p)
beta_true[signal_idx] <- runif(length(signal_idx), 0.8, 1.6) * sample(c(-1,1), length(signal_idx), TRUE)

eta <- as.numeric(Xs %*% beta_true)     # 신호
target_R2 <- 0.99                        # 더 높이면 선택 성능↑ (xbeta의 비율:noise = 0.85:0.15)
sig2_eta  <- var(eta)
sig2_eps  <- sig2_eta * (1 - target_R2) / target_R2
y <- eta + rnorm(n, sd = sqrt(sig2_eps))
y <- as.numeric(scale(y))                # 스케일 정리

## 3) 정답 테이블/결과 저장 -------------------------------------------------
signal_tbl <- data.frame(Gene = signal_genes,
                         Index = signal_idx,
                         Beta = beta_true[signal_idx])

signal_tbl[order(-abs(signal_tbl$Beta)), ]


write.csv(signal_tbl, "C:/Users/julie/Desktop/SAMC/signal_genes_20_truth.csv", row.names = FALSE)
write.csv(data.frame(y = y), "C:/Users/julie/Desktop/SAMC/y_continuous_R2.csv", row.names = FALSE)
saveRDS(Xs, "C:/Users/julie/Desktop/SAMC/Xs_for_generation.rds")

cat("저장 완료:\n",
    "- signal_genes_50_truth.csv (정답)\n",
    "- y_continuous_R2_0.85.csv (연속형 y)\n",
    "- Xs_for_generation.rds (생성에 쓴 표준화 X)\n", sep = "")


################################################################################
expr_pruned <- read.csv(file_path, row.names = 1, check.names = FALSE)  # (genes × samples)
X  <- t(as.matrix(expr_pruned))   # (n × p)
n  <- nrow(X); 
p  <- ncol(X)
cat("n × p =", n, "×", p, "\n")

# 표준화 (y 생성용)
Xs <- scale(X)

## 1) 신호 20개 랜덤 선택  -------------------------
set.seed(2025)

target_k <- 20
signal_idx   <- sort(sample(1:p, target_k, replace = FALSE))
signal_genes <- colnames(Xs)[signal_idx]

cat("선택된 신호 수:", length(signal_idx), "\n")
print(signal_genes)

## 2) 연속형 y 생성 : 신호를 더 강하게 --------------------------------------
set.seed(2026)

beta_true <- numeric(p)
# 더 강한 효과: [1.5, 3.0] 구간에서 ± 부호
beta_true[signal_idx] <- runif(target_k, 1.5, 3.0) * sample(c(-1, 1), target_k, TRUE)

eta <- as.numeric(Xs %*% beta_true)  # 순수 신호
target_R2 <- 0.95                     # 신호 95%, 노이즈 5% 수준

sig2_eta <- var(eta)
sig2_eps <- sig2_eta * (1 - target_R2) / target_R2

y <- eta + rnorm(n, sd = sqrt(sig2_eps))
y <- as.numeric(scale(y))

## 3) 정답 테이블 및 저장 ----------------------------------------------------
signal_tbl <- data.frame(
  Gene  = signal_genes,
  Index = signal_idx,
  Beta  = beta_true[signal_idx]
)

signal_tbl <- signal_tbl[order(-abs(signal_tbl$Beta)), ]

print(signal_tbl)

write.csv(signal_tbl,
          "C:/Users/julie/Desktop/SAMC/signal_genes_20_truth_strong.csv",
          row.names = FALSE)

write.csv(data.frame(y = y),
          "C:/Users/julie/Desktop/SAMC/y_continuous_R2_0.95_strong.csv",
          row.names = FALSE)

saveRDS(Xs, "C:/Users/julie/Desktop/SAMC/Xs_for_generation.rds")

cat("저장 완료:\n",
    "- signal_genes_20_truth_strong.csv (정답)\n",
    "- y_continuous_R2_0.95_strong.csv (연속형 y)\n",
    "- Xs_for_generation.rds (생성에 쓴 표준화 X)\n", sep = "")