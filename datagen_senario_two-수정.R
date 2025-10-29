# ----- 1. SNP 데이터 불러오기 -----
snp_matrix <- as.matrix(read.table("C:/Users/julie/Desktop/SAMC/real/data/SNP.txt", sep = "\t", header = FALSE))
dim(snp_matrix)  # 50 x 10000

# ----- 2. 설정 -----
#set.seed(20251020)  # 재현 원하시면 주석 해제

# ① 10개의 causal SNP 선택
snp_vars0 <- sort(sample(1:1000, 10))

# ② correlated SNP 찾기
lt.pt <- seq(from=1001, to=10000, by=1000)
rt.pt <- seq(from=2000, to=10000, by=1000)

snp_vars1 <- NULL
for (j in 1:10) {
  sel.part <- sort(sample(1:9)[1:4])
  for (k in 1:4) {
    corr.vec <- rep(NA, 1000)
    temp.loc <- lt.pt[sel.part[k]]:rt.pt[sel.part[k]]
    tempX <- snp_matrix[, temp.loc]
    for (m in 1:1000) {
      corr.vec[m] <- cor(snp_matrix[, snp_vars0[j]], tempX[, m])
    }
    corr.vec <- abs(corr.vec)
    temp.var <- temp.loc[which(corr.vec == max(corr.vec))[1]]
    snp_vars1 <- c(snp_vars1, temp.var)
  }
}

# ③ 최종 변수 (causal + correlated)
snp_vars <- sort(c(snp_vars0, snp_vars1))
available_vars <- snp_vars
X <- snp_matrix[, available_vars]

# ----- 3. 로지스틱 모형 -----
coefs <- rep(0.15, length(available_vars))
intercept <- -5
linear_pred <- X %*% coefs + intercept
prob <- 1 / (1 + exp(-linear_pred))

# ----- 4. 반응변수 생성 -----
binary_outcome <- rbinom(nrow(snp_matrix), size = 1, prob = prob)

# ----- 5. 결과 저장 -----
write.table(X, file = "C:/Users/julie/Desktop/SAMC/X2.txt", row.names = FALSE, col.names = FALSE, sep = "\t")
write.table(binary_outcome, file = "C:/Users/julie/Desktop/SAMC/y2.txt", row.names = FALSE, col.names = FALSE, sep = "\t")
write.table(snp_vars0, file = "C:/Users/julie/Desktop/SAMC/true_causal_SNPs_two.txt", row.names = FALSE, col.names = FALSE, sep = "\t")

# ----- 6. 확인 -----
cat("✅ Simulation complete.\n")
cat("X: ", nrow(X), "samples ×", ncol(X), "variables\n")
cat("y: mean =", mean(binary_outcome), "(proportion of 1s)\n")
cat("True causal SNP indices saved to true_causal_SNPs.txt\n")

cor_X <- cor(X)
cor_X[1:5, 1:5]
