# ===== 1. SNP 전체 데이터 불러오기 =====
snp_matrix <- as.matrix(read.table("C:/Users/julie/Desktop/SAMC/real/data/SNP.txt", sep="\t", header=FALSE))
dim(snp_matrix)  # 50 x 10000

set.seed(1234)
snp_cor_matrix <- cor(snp_matrix)
print(snp_cor_matrix[1:10, 1:10])

# ===== 2. 유효 SNP(정답 변수) 지정 =====
snp_vars <- c(1,2,3,4,5,
              1001,1002,1003,1004,1005,
              2001,2002,2003,2004,2005,
              3001,3002,3003,3004,3005,
              4001,4002,4003,4004,4005,
              5001,5002,5003,5004,5005,
              6001,6002,6003,6004,6005,
              7001,7002,7003,7004,7005,
              8001,8002,8003,8004,8005,
              9001,9002,9003,9004,9005)
available_vars <- snp_vars[snp_vars <= ncol(snp_matrix)]

# ===== 3. 로지스틱 회귀계수 설정 =====
coefs <- rep(0, ncol(snp_matrix))   # 기본적으로 모든 SNP는 영향 0
coefs[available_vars] <- 0.15        # 유효 변수 50개만 효과 부여
intercept <- -5

# ===== 4. 확률 및 반응값 생성 =====
linear_pred <- snp_matrix %*% coefs + intercept
prob <- 1 / (1 + exp(-linear_pred))
binary_outcome <- rbinom(nrow(snp_matrix), size=1, prob=prob)

# ===== 5. 결과 저장 =====
# (1) 전체 SNP 데이터 저장 (50x10000)
write.table(snp_matrix,
            file="C:/Users/julie/Desktop/SAMC/real/data/X_1.txt",
            row.names=FALSE, col.names=FALSE, sep="\t")

# (2) 반응변수 저장
write.table(binary_outcome,
            file="C:/Users/julie/Desktop/SAMC/real/data/y_1.txt",
            row.names=FALSE, col.names=FALSE, sep="\t")

# (3) 실제 유효 SNP(정답) 저장
write.table(available_vars,
            file="C:/Users/julie/Desktop/SAMC/real/data/true_signal_indices1.txt",
            row.names=FALSE, col.names=FALSE, sep="\t")

# (4) 확인 출력
cat("✅ Full dataset created.\n")
cat("X_full: ", nrow(snp_matrix), "samples ×", ncol(snp_matrix), "SNPs\n")
cat("Number of true signal SNPs:", length(available_vars), "\n")
cat("Mean of y (Pr(y=1)):", mean(binary_outcome), "\n")
cor_y <- apply(snp_matrix, 2, function(x) cor(x, binary_outcome))
cor_y[1:5, 1:5]
