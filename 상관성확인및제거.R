file_path <- "C:/Users/julie/Desktop/SAMC/GSE2990_RMA_linear_IQR1.5.csv"

# CSV 파일 읽기
expr_filtered_rma_lin <- read.csv(file_path, row.names = 1, check.names = FALSE)

cat("데이터 차원:", dim(expr_filtered_rma_lin)[1], "genes ×", dim(expr_filtered_rma_lin)[2], "samples\n")


cor_matrix <- cor(t(expr_filtered_rma_lin), method = "pearson")

# 상관계수의 요약 통계
summary(as.vector(cor_matrix[upper.tri(cor_matrix)]))



# 절댓값 상관계수가 0.6 초과하는 유전자 쌍 찾기
high_cor_pairs <- which(abs(cor_matrix) > 0.5 & abs(cor_matrix) < 1, arr.ind = TRUE)
high_cor_pairs <- high_cor_pairs[high_cor_pairs[,1] < high_cor_pairs[,2], ]

# 데이터프레임으로 변환
high_cor_df <- data.frame(
  Gene1 = rownames(cor_matrix)[high_cor_pairs[,1]],
  Gene2 = colnames(cor_matrix)[high_cor_pairs[,2]],
  Correlation = cor_matrix[high_cor_pairs]
)

# 상관계수 절댓값 기준으로 정렬
high_cor_df <- high_cor_df[order(-abs(high_cor_df$Correlation)), ]

# 결과 확인
cat("상관계수 |r| > 0.6 인 유전자 쌍 수:", nrow(high_cor_df), "\n")
head(high_cor_df, 10)


library(caret)

threshold <- 0.5
high_cor_indices <- findCorrelation(cor_matrix, cutoff = threshold)

removed_genes_A <- rownames(cor_matrix)[high_cor_indices]
expr_pruned_A <- expr_filtered_rma_lin[-high_cor_indices, ]

cat("[A] 기준 |r| >", threshold, "\n")
cat("  제거된 유전자 수:", length(removed_genes_A), "\n")
cat("  남은 유전자 수:", nrow(expr_pruned_A), "\n\n")
cat("최종 데이터 차원:", nrow(expr_pruned_A), "genes ×", ncol(expr_pruned_A), "samples\n")


write.csv(expr_pruned_A,
          "C:/Users/julie/Desktop/SAMC/GSE2990_RMA_linear_IQR1.5_r0.5.csv",
          row.names = TRUE)
