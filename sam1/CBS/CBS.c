#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

typedef enum {
    MOVE_ADD,
    MOVE_DEL,
    MOVE_INVALID
} move_type_t;

// 문자열을 move_type으로 변환
move_type_t parse_move(const char* move_str) {
    if (strcmp(move_str, "add") == 0) return MOVE_ADD;
    if (strcmp(move_str, "del") == 0) return MOVE_DEL;
    return MOVE_INVALID;
}

// 배열에서 특정 값을 가진 인덱스들을 찾는 함수
int find_indices(const int* array, int size, int value, int* indices) {
    int count = 0;
    for (int i = 0; i < size; i++) {
        if (array[i] == value) {
            indices[count] = i;
            count++;
        }
    }
    return count;
}

// 배열에서 특정 값을 제외한 인덱스들을 찾는 함수
int find_indices_except(const int* indices, int size, int except_value, int* result) {
    int count = 0;
    for (int i = 0; i < size; i++) {
        if (indices[i] != except_value) {
            result[count] = indices[i];
            count++;
        }
    }
    return count;
}

// 확률 배열에 따른 가중 랜덤 선택
int weighted_random_choice(const int* choices, const double* probabilities, int num_choices) {
    double random_val = (double)rand() / RAND_MAX;
    double cumulative = 0.0;
    
    for (int i = 0; i < num_choices; i++) {
        cumulative += probabilities[i];
        if (random_val <= cumulative) {
            return choices[i];
        }
    }
    
    // 부동소수점 오차로 인해 여기까지 올 경우 마지막 선택지 반환
    return choices[num_choices - 1];
}

// 배열의 합 계산
double array_sum(const double* array, int size) {
    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        sum += array[i];
    }
    return sum;
}

// 배열 정규화 (합이 1이 되도록)
void normalize_array(double* array, int size) {
    double sum = array_sum(array, size);
    if (sum > 0) {
        for (int i = 0; i < size; i++) {
            array[i] /= sum;
        }
    }
}

// 2D 배열 접근을 위한 매크로
#define R_ACCESS(R, i, j, p) ((R)[(i) * (p) + (j)])

/**
 * CBS 알고리즘의 한 step (Addition 또는 Deletion)
 * 
 * Parameters:
 * gamprec: 1D 배열, 0/1 벡터 (변수 포함 여부)
 * gamnew: 출력용 1D 배열, 한 step 이후의 0/1 벡터
 * R: 2D 배열, 변수 간 부분 상관 행렬 (p x p), row-major order
 * p: 변수의 개수
 * move: 'add' 또는 'del'
 * 
 * Returns: 성공시 0, 실패시 -1
 */
int cbs_step(const int* gamprec, int* gamnew, const double* R, int p, move_type_t move) {
    // gamnew를 gamprec로 초기화
    memcpy(gamnew, gamprec, p * sizeof(int));
    
    // 0과 1의 위치 찾기
    int* poszeros = (int*)malloc(p * sizeof(int));
    int* posones = (int*)malloc(p * sizeof(int));
    
    if (!poszeros || !posones) {
        free(poszeros);
        free(posones);
        printf("메모리 할당 실패\n");
        return -1;
    }
    
    int num_zeros = find_indices(gamprec, p, 0, poszeros);
    int num_ones = find_indices(gamprec, p, 1, posones);
    
    if (num_ones == 0) {
        printf("포함된 변수가 없습니다.\n");
        free(poszeros);
        free(posones);
        return -1;
    }
    
    // posones에서 랜덤 선택
    int choice00 = posones[rand() % num_ones];
    
    if (move == MOVE_ADD) {
        if (num_zeros == 0) {
            printf("더 추가할 변수가 없습니다.\n");
            free(poszeros);
            free(posones);
            return -1;
        }
        
        int temp_add = choice00;
        
        // 1 - abs(부분상관) 계산
        double* p_abscorr_min = (double*)malloc(num_zeros * sizeof(double));
        if (!p_abscorr_min) {
            printf("메모리 할당 실패\n");
            free(poszeros);
            free(posones);
            return -1;
        }
        
        for (int i = 0; i < num_zeros; i++) {
            double abscorr = fabs(R_ACCESS(R, temp_add, poszeros[i], p));
            p_abscorr_min[i] = 1.0 - abscorr;
        }
        
        // 확률화(정규화)
        normalize_array(p_abscorr_min, num_zeros);
        
        // 확률적 선택
        int temp_choice = weighted_random_choice(poszeros, p_abscorr_min, num_zeros);
        gamnew[temp_choice] = 1;
        
        free(p_abscorr_min);
        
    } else if (move == MOVE_DEL) {
        // 삭제할 변수가 없으면 그대로 반환
        if (num_ones <= 1) {
            printf("더 이상 삭제할 변수가 없습니다.\n");
            free(poszeros);
            free(posones);
            return -1;
        }
        
        int temp_del = choice00;
        
        // temp_del을 제외한 posones의 인덱스들
        int* ind1 = (int*)malloc((num_ones - 1) * sizeof(int));
        if (!ind1) {
            printf("메모리 할당 실패\n");
            free(poszeros);
            free(posones);
            return -1;
        }
        
        int num_ind1 = find_indices_except(posones, num_ones, temp_del, ind1);
        
        // abs(부분상관) 계산
        double* p_abscorr_max = (double*)malloc(num_ind1 * sizeof(double));
        if (!p_abscorr_max) {
            printf("메모리 할당 실패\n");
            free(poszeros);
            free(posones);
            free(ind1);
            return -1;
        }
        
        for (int i = 0; i < num_ind1; i++) {
            p_abscorr_max[i] = fabs(R_ACCESS(R, temp_del, ind1[i], p));
        }
        
        // 확률화(정규화)
        normalize_array(p_abscorr_max, num_ind1);
        
        // 확률적 선택
        int temp_choice = weighted_random_choice(ind1, p_abscorr_max, num_ind1);
        gamnew[temp_choice] = 0;
        
        free(ind1);
        free(p_abscorr_max);
        
    } else {
        printf("move는 'add' 또는 'del'이어야 합니다.\n");
        free(poszeros);
        free(posones);
        return -1;
    }
    
    free(poszeros);
    free(posones);
    return 0;
}

// 테스트용 함수들
void print_array(const int* array, int size, const char* name) {
    printf("%s: [", name);
    for (int i = 0; i < size; i++) {
        printf("%d", array[i]);
        if (i < size - 1) printf(", ");
    }
    printf("]\n");
}

void print_matrix(const double* matrix, int rows, int cols, const char* name) {
    printf("%s:\n", name);
    for (int i = 0; i < rows; i++) {
        printf("  [");
        for (int j = 0; j < cols; j++) {
            printf("%6.3f", R_ACCESS(matrix, i, j, cols));
            if (j < cols - 1) printf(", ");
        }
        printf("]\n");
    }
    printf("\n");
}

// 테스트 예제
int main() {
    srand((unsigned int)time(NULL));
    
    // 예제 데이터
    const int p = 5;  // 변수 개수
    
    // 초기 gamprec (일부 변수만 포함)
    int gamprec[5] = {1, 0, 1, 0, 1};
    int gamnew[5];
    
    // 예제 부분 상관 행렬 (5x5)
    double R[25] = {
        1.0,  0.3, -0.2,  0.1,  0.4,
        0.3,  1.0,  0.5, -0.1,  0.2,
        -0.2,  0.5,  1.0,  0.3, -0.3,
        0.1, -0.1,  0.3,  1.0,  0.6,
        0.4,  0.2, -0.3,  0.6,  1.0
    };
    
    printf("CBS Algorithm Test\n");
    printf("===================\n\n");
    
    print_array(gamprec, p, "Initial gamprec");
    print_matrix(R, p, p, "Partial Correlation Matrix R");
    
    // Addition test
    printf("Testing ADD move:\n");
    if (cbs_step(gamprec, gamnew, R, p, MOVE_ADD) == 0) {
        print_array(gamnew, p, "After ADD");
    }
    printf("\n");
    
    // Deletion test
    printf("Testing DEL move:\n");
    if (cbs_step(gamprec, gamnew, R, p, MOVE_DEL) == 0) {
        print_array(gamnew, p, "After DEL");
    }
    printf("\n");
    
    // 여러 번의 스텝 시뮬레이션
    printf("Multiple steps simulation:\n");
    int current_gam[5];
    memcpy(current_gam, gamprec, p * sizeof(int));
    
    for (int step = 0; step < 10; step++) {
        move_type_t move = (rand() % 2 == 0) ? MOVE_ADD : MOVE_DEL;
        const char* move_str = (move == MOVE_ADD) ? "ADD" : "DEL";
        
        printf("Step %d (%s): ", step + 1, move_str);
        print_array(current_gam, p, "");
        
        int temp_gam[5];
        if (cbs_step(current_gam, temp_gam, R, p, move) == 0) {
            memcpy(current_gam, temp_gam, p * sizeof(int));
            printf("         -> ");
            print_array(current_gam, p, "");
        } else {
            printf("         -> Move failed, staying same\n");
        }
        printf("\n");
    }
    
    return 0;
}