# Read SNP.txt as matrix
snp_matrix <- as.matrix(read.table("SNP.txt", sep = "\t", header = FALSE))
dim(snp_matrix)  #50x10000
snp_matrix

# total number of tests for this scenario (500)

# Set seed for reproducibility
set.seed(1234)

# Define the SNP variables to use for logistic regression
snp_vars <- c(1,2,3,4,5,1001,1002,1003,1004,1005,2001,2002,2003,2004,2005,3001,3002,3003,3004,3005,4001,4002,4003,4004,4005,5001,5002,5003,5004,5005,6001,6002,6003,6004,6005,7001,7002,7003,7004,7005,8001,8002,8003,8004,8005,9001,9002,9003,9004,9005)
length(snp_vars)

# Check if all specified columns exist in the matrix
available_vars <- snp_vars[snp_vars <= ncol(snp_matrix)]

# Extract the specified SNP variables
X <- snp_matrix[, available_vars]
dim(X)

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


