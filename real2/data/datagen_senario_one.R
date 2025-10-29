snp_matrix <- as.matrix(read.table("C:/Users/julie/Desktop/SAMC/real/data/SNP.txt", sep = "\t", header = FALSE))
dim(snp_matrix)  # 50x10000

cor_matrix <- cor(snp_matrix, use = "pairwise.complete.obs", method = "pearson")
dim(cor_matrix)# Set seed for reproducibility
write.csv(cor_matrix, file = "C:/Users/julie/Desktop/snp_correlation.csv", row.names = FALSE)


# Define the SNP variables to use for logistic regression
snp_vars <- c(1,2,3,4,5,1001,1002,1003,1004,1005,
              2001,2002,2003,2004,2005,3001,3002,3003,3004,3005,
              4001,4002,4003,4004,4005,5001,5002,5003,5004,5005,
              6001,6002,6003,6004,6005,7001,7002,7003,7004,7005,
              8001,8002,8003,8004,8005,9001,9002,9003,9004,9005)

# Check if all specified columns exist in the matrix
available_vars <- snp_vars[snp_vars <= ncol(snp_matrix)]

# Extract the specified SNP variables
X <- snp_matrix[, available_vars]

# Generate coefficients for logistic regression
# *** 수정: 0과 1이 섞여 나오도록 계수를 0.15로 변경합니다 ***
n_vars <- length(available_vars)
coefs <- rep(0.15, n_vars) 

# Calculate linear predictor
linear_pred <- X %*% coefs

# Add intercept
intercept <- -5  # This controls the baseline probability
linear_pred <- linear_pred + intercept

# Convert to probabilities using logistic function
prob <- 1 / (1 + exp(-linear_pred))

# --- 3. 단일 y 생성 ---
# (시뮬레이션 루프 제거, y 1회만 생성)
cat("Generating single binary outcome (y)...\n")
binary_outcome <- rbinom(nrow(snp_matrix), size = 1, prob = prob)
print("--- Y (binary_outcome) 분포 ---")
print(table(binary_outcome)) # 이제 0과 1이 섞여 나옵니다.


# --- 4. Y, X 변수 간 전체 상관 행렬 계산 ---

cat("\n--- 10001 x 10001 전체 상관 행렬 ... ---\n")

# 1. 데이터 결합 (y와 10000개 snp)
combined_data <- cbind(y = binary_outcome, snp_matrix)

# 2. 전체 상관 행렬 계산
full_cor_matrix <- cor(combined_data)

# 3. 차원 확인
cat("전체 상관 행렬 차원:\n")
print(dim(full_cor_matrix)) # 10001 x 10001

# 4. 일부 확인 (y와 첫 10개 SNP 간의 상관관계)
# (1:11을 사용하여 y + SNP 10개 확인)
cat("\n--- 상관 행렬 일부 확인 (y 및 첫 10개 SNP) ---\n")
print(full_cor_matrix[1:11, 1:11])

