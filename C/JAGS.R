#install.packages("rjags")

library(rjags)

## 1. Specify the model

# 가능도 함수와 사전분포에 대해 정의
mod_string = " model {
  for (i in 1:n) {
    y[i] ~ dnorm(mu, 1.0/sig2)
  }
  
  mu ~ dt(0.0, 1.0/1.0, 1)
  sig2 = 1.0
} "

# R에서는 평균과 표준편차를 rnorm()의 모수로 받지만, 
# JAGS에서는 표준편차 대신 분산의 역수인 Precision을 모수로 받는다.


## 2. Set up the model

# 데이터와 초기값을 설정
# jags.model()을 이용하여 모델의 코드를 컴파일
set.seed(777)

y = c(1.2, 1.4, -0.5, 0.3, 0.9, 
      2.3, 1.0, 0.1, 1.3, 1.9)
n = length(y)

data = list(y = y, n = n)
params = c('mu')

inits = function() {
  inits = list('mu' = 0.0)
}

mod = jags.model(textConnection(mod_string), 
                 data = data, 
                 inits = inits)

## 3. Run the MCMC(Markov Chain Monte Carlo) sampler

# update()를 이용하여 모델을 학습
# 초기값부터 시작하여 주어진 Iteration 동안 데이터 생성과정을 거친다. 
# 이때, 생성된 데이터는 저장되지 않는다. 
# 이 과정은 마르코프 체인이 정상 상태(Stationary state)에 도달하도록 도움을 준다.
update(mod, 500)

mod_sim = coda.samples(model = mod, 
                       variable.names = params, 
                       n.iter = 1000)
# coda.samples()를 이용하여 학습된 모델로부터 n.iter만큼 데이터를 생성


## Post processing
summary(mod_sim)

plot(mod_sim)



