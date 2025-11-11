###############################################################
# GSE2990 Breast Cancer Data Preprocessing Script
# - Input : raw CEL files (Affymetrix)
# - Output: RMA-normalized expression matrix (CSV)
# - Author: 홍지윤 님용 (WLasso Section 4 재현)
###############################################################

# 1️⃣ 패키지 설치 (최초 1회만 필요)
if (!requireNamespace("BiocManager", quietly = TRUE))
  install.packages("BiocManager")


packages <- c("affy", "Biobase", "annotate", "hgu133a.db")
for (pkg in packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) BiocManager::install(pkg)
}

library(affy)
library(Biobase)
library(annotate)
library(hgu133a.db)  # GSE2990은 HG-U133A 플랫폼 사용

# 2️⃣ 작업 경로 설정 (필요시 수정)
setwd("C:/Users/julie/Desktop/SAMC/GSE2990_RAW")

# 3️⃣ CEL 파일 읽기
cat("📂 Reading CEL files...\n")
data_raw <- ReadAffy()

# 4️⃣ RMA 정규화 (log2 변환 포함)
cat("⚙️ Running RMA normalization...\n")
data_rma <- rma(data_raw)
expr <- exprs(data_rma)

# 5️⃣ probe → gene symbol 매핑
cat("🔎 Mapping probe IDs to gene symbols...\n")
probe_ids <- rownames(expr)
gene_symbols <- mapIds(hgu133a.db,
                       keys = probe_ids,
                       column = "SYMBOL",
                       keytype = "PROBEID",
                       multiVals = "first")

expr_annot <- as.data.frame(cbind(GeneSymbol = gene_symbols, expr))
expr_annot <- expr_annot[!is.na(expr_annot$GeneSymbol), ]

# 6️⃣ 동일 유전자 여러 probe일 경우 평균으로 통합
# 1️⃣ 문자열 → 숫자형 변환
expr_annot_fix <- expr_annot

# GeneSymbol 제외하고 나머지 모두 numeric으로 변환
expr_annot_fix[ , -1] <- lapply(expr_annot_fix[ , -1], function(x) as.numeric(as.character(x)))

# 2️⃣ ".cel.gz" 열 제거 (중복 방지)
expr_annot_fix <- expr_annot_fix[ , !grepl("\\.cel\\.gz$", names(expr_annot_fix))]

# 3️⃣ 평균 계산
expr_gene <- aggregate(. ~ GeneSymbol, data = expr_annot_fix, FUN = mean)
rownames(expr_gene) <- expr_gene$GeneSymbol
expr_gene <- expr_gene[, -1]

# 4️⃣ 결과 확인
cat("✅ Gene-level matrix created:", nrow(expr_gene), "genes ×", ncol(expr_gene), "samples\n")

head(expr_gene[, 1:3])
summary(expr_gene)


cat(paste0("✅ Gene-level expression matrix size: ",
           nrow(expr_gene), " genes × ", ncol(expr_gene), " samples\n"))

# 7️⃣ 결과 저장
write.csv(expr_gene, "C:/Users/julie/Desktop/SAMC/GSE2990_RMA.csv", row.names = TRUE)
cat("GSE2990_RMA.csv 저장 완료\n")
######################################################
# 필요 시
if (!requireNamespace("gcrma", quietly = TRUE)) BiocManager::install("gcrma")
library(gcrma)

# 1) 비로그 스케일의 GCRMA 요약
eset_gcrma_lin <- gcrma(data_raw, log = FALSE)   # <- 핵심: log=FALSE
expr_gcrma_lin <- exprs(eset_gcrma_lin)          # probeset x sample (선형)

# 2) probeset -> gene symbol (hgu133a.db 그대로 사용)
probe_ids <- rownames(expr_gcrma_lin)
gene_symbols <- AnnotationDbi::mapIds(hgu133a.db, keys = probe_ids,
                                      column = "SYMBOL", keytype = "PROBEID",
                                      multiVals = "first")

expr_annot_lin <- data.frame(GeneSymbol = gene_symbols, expr_gcrma_lin, 
                             check.names = FALSE)
expr_annot_lin <- expr_annot_lin[!is.na(expr_annot_lin$GeneSymbol), ]


# 4) IQR > 1.5 필터
iqr_lin <- apply(expr_gene_lin, 1, IQR)
expr_filtered <- expr_gene_lin[iqr_lin > 1.5, ]
cat("IQR>1.5 (비로그 GCRMA) 남은 유전자 수:", nrow(expr_filtered), "\n")

###############################################################################

# 3) 동일 유전자는 평균으로 통합(선형 스케일 유지)
expr_gene_lin <- aggregate(. ~ GeneSymbol, data = expr_annot_lin, FUN = mean)
rownames(expr_gene_lin) <- expr_gene_lin$GeneSymbol
expr_gene_lin <- expr_gene_lin[, -1]

expr_rma_lin <- 2 ^ expr_gene  # log2의 역변환

# 2) IQR > 1.5 필터
iqr_lin <- apply(expr_rma_lin, 1, IQR)
expr_filtered <- expr_rma_lin[iqr_lin > 1.5, ]
cat("IQR>1.5 (RMA 선형화) 남은 유전자 수:", nrow(expr_filtered), "\n")
write.csv(expr_filtered, "C:/Users/julie/Desktop/SAMC/GSE2990_RMA_linear_IQR1.5.csv")
cat("[RMA Linearized] IQR>1.5 filtered matrix saved\n")


