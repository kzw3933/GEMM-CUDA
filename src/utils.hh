#pragma once

#include <sys/time.h>
#include <math.h>
#include <stdio.h>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CEIL_DIV(M, N) ((M+N-1) / N)

static inline void check_cuda(cudaError_t status, const char* op) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s failed: %s\n", op, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

static inline void check_cublas(cublasStatus_t status, const char* op) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "%s failed with cuBLAS status %d\n", op, static_cast<int>(status));
        exit(EXIT_FAILURE);
    }
}


void random_init_matrix(float *matrix, half* half_matrix, int M, int N) {
    struct timeval time {};
    gettimeofday(&time, nullptr);
    srand(time.tv_usec);

    for(int row = 0; row < M; row++) {
        for(int col = 0; col < N; col++) {
            float tmp = (float) (rand() % 5) + 0.01 * (rand() % 5);
            tmp = (rand() % 2 == 0) ? tmp : tmp * (-1.);
            matrix[row*N+col] = tmp;
            half_matrix[row*N+col] = __float2half(tmp);
        }
    }
}


void checkEqualf32(const float* A, const float* B, int M, int N, float atol = 1e-2f, float rtol = 1e-2f) {
    float max_abs_diff = 0.0f;
    int max_abs_diff_row = -1;
    int max_abs_diff_col = -1;

    for(int row = 0; row < M; row++) {
        for(int col = 0; col < N; col++) {
            const float lhs = A[row * N + col];
            const float rhs = B[row * N + col];
            const float abs_diff = fabsf(lhs - rhs);
            const float tol = atol + rtol * fabsf(rhs);

            if(abs_diff > max_abs_diff) {
                max_abs_diff = abs_diff;
                max_abs_diff_row = row;
                max_abs_diff_col = col;
            }

            if(abs_diff > tol) {
                printf(
                    "NOT PASSED! (row %d, col %d) diff: left is %f, right is %f, abs diff is %f, tol is %f\n",
                    row, col, lhs, rhs, abs_diff, tol
                );
                printf(
                    "max abs diff so far: %f at (row %d, col %d)\n",
                    max_abs_diff, max_abs_diff_row, max_abs_diff_col
                );
                return;
            }
        }
    }

    printf(
        "PASSED! max abs diff is %f at (row %d, col %d)\n",
        max_abs_diff, max_abs_diff_row, max_abs_diff_col
    );
}


void gemm_f32_cpu(const float* A, const float* B, float* C, int M, int N, int K) {
    for(int row= 0; row < M; row++) {
        for(int col=0; col < N; col++) {
            C[row*N+col] = 0;
            for(int k=0; k < K; k++) {
                C[row*N+col] += A[row*K+k] * B[k*N+col];
            }
        }
    }
}
