# Read SNP.txt as matrix
snp_matrix <- as.matrix(read.table("SNP.txt", sep = "\t", header = FALSE))
dim(snp_matrix)  #50x10000
snp_matrix

# total number of tests for this scenario (500)

# Set seed for reproducibility
#set.seed(20251020)

# Define the SNP variables to use for logistic regression
snp_vars0 <- sort(sample(1:1000,10))

lt.pt=seq(from=1001,to=10000,by=1000)
rt.pt=seq(from=2000,to=10000,by=1000)

snp_vars1=NULL;
for (j in 1:10) {

  sel.part=sort(sample(1:9)[1:4])  
  
  for (k in 1:4){
    
      corr.vec=rep(NA,1000)
      temp.loc=lt.pt[sel.part[k]]:rt.pt[sel.part[k]]
      tempX=snp_matrix[,temp.loc]
      for (m in 1:1000){
          corr.vec[m]=cor(snp_matrix[,snp_vars0[j]],tempX[,m])
      } # end of m
  
      corr.vec=abs(corr.vec)
  
      temp.var=temp.loc[which(corr.vec==max(corr.vec))[1]]
      temp.var
      snp_vars1=c(snp_vars1,temp.var)
      
  } # end of k
} # end of j

snp_vars=sort(c(snp_vars0,snp_vars1))

any(duplicated(snp_vars))  # FALSE
snp_vars[duplicated(snp_vars)]

length(snp_vars)

available_vars <- snp_vars

# Extract the specified SNP variables
X <- snp_matrix[, available_vars]

# Generate coefficients for logistic regression
# Set all specified variables to have coefficient 0.1
n_vars <- length(available_vars)
coefs <- rep(0.15, n_vars)

# Calculate linear predictor
linear_pred <- X %*% coefs

# Add intercept
intercept <- -5  # This controls the baseline probability
linear_pred <- linear_pred + intercept

# Convert to probabilities using logistic function
prob <- 1 / (1 + exp(-linear_pred))

for (sim in 1:1){
  
  # Generate binary outcomes
  binary_outcome <- rbinom(nrow(snp_matrix), size = 1, prob = prob)
  
  # Create a data frame with the outcome and predictors
  data_df <- data.frame(
    outcome = binary_outcome,
    X
  )

  # Save binary outcome as bin_y1.txt
  write.table(binary_outcome, file = paste("bin_y",sim,".txt",sep=""), 
              row.names = FALSE, col.names = FALSE, sep = "\t")

}

table(binary_outcome)


