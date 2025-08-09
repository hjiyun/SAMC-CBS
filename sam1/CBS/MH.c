#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

// 타겟 분포의 비정규화된 확률 밀도 함수
double target_density(double x) {
    return exp(-0.5 * x * x) + 0.3 * exp(-(x - 3) * (x - 3) / 0.1);
}

// 지수분포 난수 생성 (scale 매개변수 사용)
double exponential_random(double scale) {
    double u = (double)rand() / RAND_MAX;
    return -scale * log(1.0 - u);
}

// 비대칭 제안 분포 샘플러
double proposal_sampler(double x_current) {
    double step = exponential_random(1.0);
    int direction = (rand() % 2 == 0) ? -1 : 1;
    return x_current + direction * step;
}

// 제안 분포의 밀도 함수 q(y | x)
double proposal_density(double y, double x) {
    double diff = y - x;
    if (diff >= 0) {
        return exp(-diff / 1.0);  // 우측 이동: 지수분포
    } else {
        return exp(diff / 1.0);   // 좌측 이동: 대칭 아님
    }
}

// 최솟값 반환 함수
double min_double(double a, double b) {
    return (a < b) ? a : b;
}

// Metropolis-Hastings 샘플링
void metropolis_hastings(double* samples, int num_samples, double initial_x) {
    double x_current = initial_x;
    
    for (int i = 0; i < num_samples; i++) {
        double x_proposal = proposal_sampler(x_current);
        
        // 비대칭 MH 비율 계산
        double numerator = target_density(x_proposal) * proposal_density(x_current, x_proposal);
        double denominator = target_density(x_current) * proposal_density(x_proposal, x_current);
        double acceptance_ratio = min_double(1.0, numerator / denominator);
        
        // 균등분포 [0,1]에서 난수 생성
        double random_val = (double)rand() / RAND_MAX;
        
        if (random_val < acceptance_ratio) {
            x_current = x_proposal;  // accept
        }
        
        samples[i] = x_current;
    }
}

// 간단한 히스토그램 출력 함수
void print_histogram(double* samples, int num_samples, int num_bins) {
    // 최솟값과 최댓값 찾기
    double min_val = samples[0], max_val = samples[0];
    for (int i = 1; i < num_samples; i++) {
        if (samples[i] < min_val) min_val = samples[i];
        if (samples[i] > max_val) max_val = samples[i];
    }
    
    double bin_width = (max_val - min_val) / num_bins;
    int* hist = (int*)calloc(num_bins, sizeof(int));
    
    // 히스토그램 카운트
    for (int i = 0; i < num_samples; i++) {
        int bin_idx = (int)((samples[i] - min_val) / bin_width);
        if (bin_idx >= num_bins) bin_idx = num_bins - 1;
        hist[bin_idx]++;
    }
    
    // 히스토그램 출력
    printf("\nHistogram of samples:\n");
    printf("Range: [%.2f, %.2f], Bin width: %.3f\n", min_val, max_val, bin_width);
    printf("Bin Center\tCount\tBar\n");
    
    int max_count = 0;
    for (int i = 0; i < num_bins; i++) {
        if (hist[i] > max_count) max_count = hist[i];
    }
    
    for (int i = 0; i < num_bins; i++) {
        double bin_center = min_val + (i + 0.5) * bin_width;
        printf("%.2f\t\t%d\t", bin_center, hist[i]);
        
        // 간단한 막대 그래프
        int bar_length = (hist[i] * 50) / max_count;
        for (int j = 0; j < bar_length; j++) {
            printf("*");
        }
        printf("\n");
    }
    
    free(hist);
}

// 기본 통계 계산
void print_statistics(double* samples, int num_samples) {
    double sum = 0.0, sum_sq = 0.0;
    double min_val = samples[0], max_val = samples[0];
    
    for (int i = 0; i < num_samples; i++) {
        sum += samples[i];
        sum_sq += samples[i] * samples[i];
        if (samples[i] < min_val) min_val = samples[i];
        if (samples[i] > max_val) max_val = samples[i];
    }
    
    double mean = sum / num_samples;
    double variance = (sum_sq / num_samples) - (mean * mean);
    double std_dev = sqrt(variance);
    
    printf("\nSample Statistics:\n");
    printf("Number of samples: %d\n", num_samples);
    printf("Mean: %.4f\n", mean);
    printf("Standard deviation: %.4f\n", std_dev);
    printf("Minimum: %.4f\n", min_val);
    printf("Maximum: %.4f\n", max_val);
}

int main() {
    // 난수 시드 설정
    srand((unsigned int)time(NULL));
    
    const int num_samples = 10000;
    const double initial_x = 0.0;
    
    // 샘플 배열 할당
    double* samples = (double*)malloc(num_samples * sizeof(double));
    if (samples == NULL) {
        fprintf(stderr, "Memory allocation failed!\n");
        return 1;
    }
    
    printf("Starting Metropolis-Hastings sampling...\n");
    printf("Number of samples: %d\n", num_samples);
    printf("Initial value: %.1f\n", initial_x);
    
    // MH 샘플링 실행
    metropolis_hastings(samples, num_samples, initial_x);
    
    printf("Sampling completed!\n");
    
    // 결과 분석
    print_statistics(samples, num_samples);
    print_histogram(samples, num_samples, 30);
    
    // 샘플 데이터를 파일에 저장 (선택사항)
    FILE* file = fopen("mh_samples.txt", "w");
    if (file != NULL) {
        fprintf(file, "# Metropolis-Hastings samples\n");
        for (int i = 0; i < num_samples; i++) {
            fprintf(file, "%.6f\n", samples[i]);
        }
        fclose(file);
        printf("\nSamples saved to 'mh_samples.txt'\n");
    }
    
    // 메모리 해제
    free(samples);
    
    return 0;
}