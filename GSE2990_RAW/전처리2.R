if (!requireNamespace("BiocManager", quietly = TRUE))
  install.packages("BiocManager")

packages <- c("affy", "Biobase", "annotate", "hgu133a.db", "gcrma")
for (pkg in packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) BiocManager::install(pkg)
}

library(affy)
library(Biobase)
library(annotate)
library(hgu133a.db)

# 2️⃣ 작업 경로 설정 --------------------------------------------------------
setwd("C:/Users/julie/Desktop/SAMC/GSE2990_RAW")

# 3️⃣ CEL 파일 읽기 --------------------------------------------------------
cat("📂 Reading CEL files...\n")
data_raw <- ReadAffy()

###############################################################
# (A) RMA-normalized (log2 scale)
###############################################################
cat("⚙Running RMA normalization (log2 scale)...\n")

# rma: data_raw 객체에 RMA 정규화를 적용합니다.
#      이 함수는 배경 보정, 분위수 정규화, log2 변환을 모두 수행합니다.
data_rma <- rma(data_raw)

#핵심 알맹이: 정규화가 완료된 "순수한 유전자 발현 값 행렬" (우리가 진짜 필요한 숫자들)
#꼬리표 (정보): 각 샘플의 이름 (GSM65316, GSM65317...)
#기타 정보: 칩의 종류(hgu133a), R이 정규화할 때 사용한 방법 로그 등

# exprs: 정규화된 data_rma 객체에서 유전자 발현 값 행렬(matrix)만 추출합니다.
#        행(row)은 Probe ID, 열(column)은 샘플(CEL 파일)입니다.
# exprs() 함수의 유일한 역할은 이 복잡한 "데이터 상자"(data_rma)를 열어서, 그 안에 있는 "핵심 알맹이 (순수한 숫자 행렬)"만 쏙 뽑아내는 역할 
expr_rma <- exprs(data_rma)

#--- Probe ID를 Gene Symbol로 변환 ---
# rownames: 발현 행렬에서 행 이름(모든 Probe ID)을 가져옵니다.
probe_ids <- rownames(expr_rma)

# mapIds: hgu133a.db 주석 데이터베이스를 사용하여 Probe ID를 Gene Symbol로 매핑합니다.
#   keys: 변환할 대상인 probe_ids
#   column: 변환하고자 하는 목표 값("SYMBOL" = 유전자 심볼)
#   keytype: 변환할 대상의 유형("PROBEID" = 프로브 ID)
#   multiVals: 하나의 프로브 ID가 여러 유전자에 매핑될 경우, "first" (첫 번째 값)만 선택
#             "프로브 ID 205241_at = 유전자 심볼 BRCA1"이라는 정보가 들어있음 
gene_symbols <- mapIds(hgu133a.db,
                       keys = probe_ids,
                       column = "SYMBOL",
                       keytype = "PROBEID",
                       multiVals = "first")

#--- 데이터 정리 및 유전자 단위 요약 ---
# data.frame: 첫 번째 열은 GeneSymbol, 나머지는 발현 데이터로 구성된 데이터 프레임 생성
expr_annot_rma <- data.frame(GeneSymbol = gene_symbols, expr_rma,
                             check.names = FALSE)

# GeneSymbol이 NA(매핑 실패)인 행(프로브)은 제거
expr_annot_rma <- expr_annot_rma[!is.na(expr_annot_rma$GeneSymbol), ]

# 동일 유전자 평균
expr_gene_rma <- aggregate(. ~ GeneSymbol, data = expr_annot_rma, FUN = mean)
rownames(expr_gene_rma) <- expr_gene_rma$GeneSymbol
expr_gene_rma <- expr_gene_rma[, -1]


# 결과 저장
write.csv(expr_gene_rma, "C:/Users/julie/Desktop/SAMC/GSE2990_RMA_log2.csv")
cat("[RMA] log2 expression matrix saved\n")
dim(expr_gene_rma)

###########################################################################
## (B) RMA 선형화 (2^RMA) 및 IQR 필터링
# (A)의 결과물인 `expr_gene_rma` (log2 스케일)에 2의 거듭제곱(2^x)을 적용하여
# 선형 스케일(linear scale) 데이터로 변환합니다.
# Zhu 논문의 IQR 1.5 기준을 적용하기 위해 스케일을 맞추는 과정입니다.
cat(" Converting RMA log2 matrix to linear scale...\n")
expr_rma_lin <- 2 ^ expr_gene_rma

iqr_lin_rma <- apply(expr_rma_lin, 1, IQR)
expr_filtered_rma_lin <- expr_rma_lin[iqr_lin_rma > 2.5, ]
cat("IQR>1.5 (RMA 선형화) 남은 유전자 수:", nrow(expr_filtered_rma_lin), "\n")

# 결과 저장
write.csv(expr_filtered_rma_lin, "C:/Users/julie/Desktop/SAMC/GSE2990_RMA_linear_IQR1.5.csv")
cat("[RMA Linearized] IQR>1.5 filtered matrix saved\n")


expr_log2 <-expr_gene_rma
cat("원본 유전자 수:", nrow(expr_log2), "\n")
dim(expr_log2)
cat("Probe 개수:", length(featureNames(data_raw)), "\n")
cat("Sample 개수:", length(sampleNames(data_raw)), "\n")


# IQR
iqr_vals <- apply(expr_log2, 1, IQR)
TH_IQR <- 0.5   # 필요하면 1.0으로 조정
expr_iqr_filtered <- expr_log2[iqr_vals > TH_IQR, ]
cat("IQR >", TH_IQR, "필터링 후:", nrow(expr_iqr_filtered), "\n")

# MAD
mad_vals <- apply(expr_log2, 1, mad)
TH_MAD <- 0.5
expr_mad_filtered <- expr_log2[mad_vals > TH_MAD, ]
cat("MAD >", TH_MAD, "필터링 후:", nrow(expr_mad_filtered), "\n")
write.csv(expr_mad_filtered,
          "C:/Users/julie/Desktop/SAMC/expr_MAD_filtered.csv")
