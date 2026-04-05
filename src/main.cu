

#include "gemm_kernels.cuh"

int main() {
    const int M = 1024;
    const int N = 1024;
    const int K = 1024;
    const int impl = kSharedMemory2dRegTilingVectorizeNoBankConflictDoubleBuffer;

    float *A = (float*) malloc(M * K * sizeof(float));
    float *B = (float*) malloc(K * N * sizeof(float));

    half *half_A = (half*) malloc(M * K * sizeof(half));
    half *half_B = (half*) malloc(K * N * sizeof(half));

    float *C = (float*) malloc(M * N * sizeof(float));
    float *C_ref = (float*) malloc(M * N * sizeof(float));

    float *dA, *dB, *dC;
    half *half_dA, *half_dB;

    check_cuda(cudaMalloc((void**)&dA, M * K * sizeof(float)), "cudaMalloc(dA)");
    check_cuda(cudaMalloc((void**)&half_dA, M * K * sizeof(half)), "cudaMalloc(half_dA)");
    check_cuda(cudaMalloc((void**)&dB, K * N * sizeof(float)), "cudaMalloc(dB)");
    check_cuda(cudaMalloc((void**)&half_dB, K * N * sizeof(half)), "cudaMalloc(half_dB)");
    check_cuda(cudaMalloc((void**)&dC, M * N * sizeof(float)), "cudaMalloc(dC)");

    random_init_matrix(A, half_A, M, K);
    random_init_matrix(B, half_B, K, N);
    gemm_f32_cpu(A, B, C_ref, M, N, K);

    check_cuda(cudaMemcpy(dA, A, M * K * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy(A)");
    check_cuda(cudaMemcpy(half_dA, half_A, M * K * sizeof(half), cudaMemcpyHostToDevice), "cudaMemcpy(half_A)");

    check_cuda(cudaMemcpy(dB, B, K * N * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy(B)");
    check_cuda(cudaMemcpy(half_dB, half_B, K * N * sizeof(half), cudaMemcpyHostToDevice), "cudaMemcpy(half_B)");


    launch_gemm_f32(dA, dB, dC, half_dA, half_dB,  M, N, K, impl);

    check_cuda(cudaMemcpy(C, dC, M * N * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy(C)");
    checkEqualf32(C, C_ref, M, N);

    free(A);
    free(B);
    free(C);
    free(C_ref);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return 0;
}
