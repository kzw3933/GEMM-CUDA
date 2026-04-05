#include <stdio.h>
#include <stdlib.h>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#include "utils.hh"


enum GemmImpl {
    kNaive = 0,
    kNaiveReorder = 1,
    kSharedMemory = 2,
    kSharedMemory1DRegTiling = 3,
    kSharedMemory2DRegTiling = 4,
    kSharedMemory2dRegTilingVectorize = 5,
    kSharedMemory2dRegTilingVectorizeNoBankConflict = 6,
    kSharedMemory2dRegTilingVectorizeNoBankConflictDoubleBuffer = 7,
    kCublas = 8,
    kCublasEx = 9,
    kTensorCore = 10,
};


// 0. 最基础的 naive GEMM。
//
// 线程与输出映射：
// - block 采用二维组织，blockDim = [BLOCK_SIZE_N, BLOCK_SIZE_M]
// - threadIdx.x 对应输出矩阵 C 的列坐标
// - threadIdx.y 对应输出矩阵 C 的行坐标
// - 每个线程只负责一个输出元素 C[C_row, C_col]
//
// 访存与计算映射：
// - 线程计算单个输出元素时，会沿 K 维做完整点积
// - A 按行主序存储，线程会顺序读取 A[C_row, 0:K)
// - B 按行主序存储，线程会顺序读取 B[0:K, C_col]
// - 最后每个线程将一个标量写回 C[C_row, C_col]
//
// 这个版本的主要瓶颈：
// - 不同线程会重复从 global memory 读取同一批 A/B 元素，数据复用几乎完全依赖硬件 cache
// - 单个线程计算量小，访存量相对大，整体更容易受 memory bandwidth 限制
// - 对 B 来说，同一 warp 内线程在固定 k 时读取连续列，局部 coalescing 较好
// - 但对 A 来说，同一 warp 内常常有多个线程重复读取同一个 A[C_row, k]，仍然存在明显冗余
__global__ void gemm_naive_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    int t_global_x = blockIdx.x * blockDim.x + threadIdx.x;
    int t_global_y = blockIdx.y * blockDim.y + threadIdx.y;

    int C_row = t_global_y;
    int C_col = t_global_x;

    if (C_row < M && C_col < N) {
        float ans = 0.;
        for(int k = 0; k < K; k++) {
            ans += A[C_row * K + k] * B[k * N + C_col];
        }

        C[C_row * N + C_col] = ans;
    }
}


// naive kernel 的 launch 配置：
// - 一个 block 负责 C 上一个 16 x 16 的 tile
// - grid.x 沿 N 维展开，grid.y 沿 M 维展开
void run_gemm_naive_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    int BLOCK_SIZE_M = 8;
    int BLOCK_SIZE_N = 32;

    dim3 block(BLOCK_SIZE_N, BLOCK_SIZE_M);
    dim3 grid((N + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N, (M + BLOCK_SIZE_M - 1) / BLOCK_SIZE_M);

    gemm_naive_f32<<<grid, block>>>(A, B, C, M, N, K);
    check_cuda(cudaGetLastError(), "gemm_naive_f32 launch");
    check_cuda(cudaDeviceSynchronize(), "gemm_naive_f32 execution");
}


// 1. 对 block 调度顺序做重排的 naive GEMM。
//
// 核心思路：
// - 计算逻辑仍然是“一个线程计算一个 C 元素”，单线程的访存与 FMA 过程和 naive 完全相同
// - 变化点不在 block 内部，而在于“逻辑上的 block 遍历顺序”
// - 这里把原本二维 grid 上的 block 坐标展平成一维 blockIdx.x，然后按 GROUP_SIZE_M 做分组重排
//
// 重排后的 block 映射：
// - 原始二维含义仍然是：block 覆盖 C 上一个 [blockDim.y, blockDim.x] 的 tile
// - 但物理 launch 顺序不再是简单的按 row-major 或 col-major 遍历整个二维 grid
// - 一个 group 内优先覆盖若干相邻的 row tiles，再跳到下一个 col tile
// - 这样希望让相近时间被调度到同一 SM 的 block 更可能访问到相邻的 A 行块或 B 列块，
//   从而提高 L2 / 只读 cache 的命中率
//
// 线程与输出映射：
// - threadIdx.y 映射到当前 tile 内的行偏移
// - threadIdx.x 映射到当前 tile 内的列偏移
// - 每个线程依旧只负责一个输出元素 C[C_row, C_col]
//
template<int GROUP_SIZE_M>
__global__ void gemm_naive_reorder_f32(const float *A, const float *B,  float *C, int M, int N, int K, int BLOCKS_along_ROW) {
    int t_block_group_idx = blockIdx.x / (BLOCKS_along_ROW * GROUP_SIZE_M);
    int t_block_group_offset = blockIdx.x % (BLOCKS_along_ROW * GROUP_SIZE_M);

    int C_row = threadIdx.y + (t_block_group_idx * GROUP_SIZE_M + (t_block_group_offset % GROUP_SIZE_M)) * blockDim.y;
    int C_col = threadIdx.x + (t_block_group_offset / GROUP_SIZE_M) * blockDim.x;

    if (C_row < M && C_col < N) {
        float ans = 0.;
        for(int k = 0; k < K; k++) {
            ans += A[C_row * K + k] * B[k * N + C_col];
        }

        C[C_row * N + C_col] = ans;
    }
}

// reorder kernel 的 launch 配置：
// - 仍然使用 16 x 16 的计算 tile
// - 将二维 block 网格展平成一维 grid.x，交给 kernel 内部恢复逻辑坐标
// - GROUP_SIZE_M 决定“按行分组”的粒度；值越大，越倾向于让一批相邻 row tiles 更早被调度
void run_gemm_naive_reorder_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    const int BLOCK_SIZE_M = 16;
    const int BLOCK_SIZE_N = 32;

    const int GROUP_SIZE_M = 2;
    const int BLOCKS_along_ROW = CEIL_DIV(N, BLOCK_SIZE_N);
    const int BLOCKS_along_COL = CEIL_DIV(M, BLOCK_SIZE_M);
    
    dim3 block(BLOCK_SIZE_N, BLOCK_SIZE_M);
    dim3 grid(BLOCKS_along_ROW * BLOCKS_along_COL);


    gemm_naive_reorder_f32<GROUP_SIZE_M><<<grid, block>>>(A, B, C, M, N, K, BLOCKS_along_ROW);
    check_cuda(cudaGetLastError(), "gemm_naive_reorder_f32 launch");
    check_cuda(cudaDeviceSynchronize(), "gemm_naive_reorder_f32 execution");
}



// 2. 使用 shared memory 做 tile 级复用的 GEMM。
//
// 核心思路：
// - 仍然是“一个线程负责一个输出元素”
// - 先把 A/B 在当前 k 分块上的 tile 搬到 shared memory，再在 block 内复用
//
// 线程与输出映射：
// - blockDim = [BLOCK_SIZE, BLOCK_SIZE]
// - 一个 block 覆盖 C 的一个 BLOCK_SIZE x BLOCK_SIZE tile
// - threadIdx.y / threadIdx.x 对应该 tile 内的行/列偏移
//
// shared memory 装载映射：
// - As[ty][tx] = A[C_row, k + tx]
// - Bs[ty][tx] = B[k + ty, C_col]
// - 同步后，每个线程用 As 的一行和 Bs 的一列做 BLOCK_SIZE 次乘加
//
// 隐含约束（本实现重要）：
// - 一线程加载一个元素，因此线程数 == tile 元素数
// - 也即 BM = BN = BK = BLOCK_SIZE（否则需要额外装载/循环）
//
template<int BLOCK_SIZE>
__global__ void gemm_shared_memory_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];

    int C_row = blockIdx.y * blockDim.y + threadIdx.y;
    int C_col = blockIdx.x * blockDim.x + threadIdx.x;

    float ans = 0.;

    for(int k = 0; k < K; k += BLOCK_SIZE) {
        As[threadIdx.y][threadIdx.x] = (C_row < M && C_col < N) ? A[C_row * K + k + threadIdx.x] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (C_row < M && C_col < N) ? B[(k+threadIdx.y) * N + C_col] : 0.0f;

        __syncthreads();

        for(int innerk = 0; innerk < BLOCK_SIZE; innerk ++) {
            ans += As[threadIdx.y][innerk] * Bs[innerk][threadIdx.x];
        }

        __syncthreads();
    }

    if(C_row < M && C_col < N) {
        C[C_row * N + C_col] = ans;
    }
}



// shared memory kernel 的 launch 配置：
// - 一个 block 负责 C 上一个 BLOCK_SIZE x BLOCK_SIZE 的 tile
// - grid.x 沿 N 维展开，grid.y 沿 M 维展开
// - 当前实现要求 kernel 内的 blockIdx.x / blockIdx.y 按二维 tile 坐标解释
void run_gemm_shared_memory_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    const int BLOCK_SIZE = 32;

    const int BLOCKS_along_ROW = CEIL_DIV(N, BLOCK_SIZE);
    const int BLOCKS_along_COL = CEIL_DIV(M, BLOCK_SIZE);
    
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid(BLOCKS_along_ROW, BLOCKS_along_COL);


    gemm_shared_memory_f32<BLOCK_SIZE><<<grid, block>>>(A, B, C, M, N, K);
    check_cuda(cudaGetLastError(), "gemm_shared_memory_f32 launch");
    check_cuda(cudaDeviceSynchronize(), "gemm_shared_memory_f32 execution");
}

// 3. 使用 shared memory + 1D register tiling 的 GEMM。
//
// 核心思路：
// - 线程不再只算 1 个输出，而是固定 1 列并连续计算 TM 个输出行
// - 每线程用长度 TM 的寄存器数组 C_tile 做局部累加
//
// 线程与输出映射：
// - 一个 block 覆盖 C 的 BM x BN tile
// - blockDim.x = BM * BN / TM
// - 单线程计算一个 TM x 1 的输出微块
//
// 共享内存装载（每线程加载 1 个元素）：
// - As 是 BM x BK，Bs 是 BK x BN
// - 为保证线程数既能覆盖输出，又能覆盖 A/B tile 装载，要求：
//   BM * BN / TM = BM * BK = BK * BN
// - 也即一线程刚好加载一个 A 元素 + 一个 B 元素
//
template<int BM, int BN, int BK, int TM>
__global__ void gemm_shared_memory_1d_reg_tiling_f32(
    const float *A, const float *B, float *C,
    int M, int N, int K
) {
    __shared__ float As[BM*BK];
    __shared__ float Bs[BK*BN];

    float C_tile[TM]={0.};

    int THREADS_along_ROW_PER_BLOCK = BN;

    int t_row = threadIdx.x / THREADS_along_ROW_PER_BLOCK;
    int t_col = threadIdx.x % THREADS_along_ROW_PER_BLOCK;

    int C_block_row = blockIdx.y * BM;
    int C_col = blockIdx.x * BN + (threadIdx.x % THREADS_along_ROW_PER_BLOCK);

    int A_row = blockIdx.y * BM + threadIdx.x / BK;
    int B_col = blockIdx.x * BN + threadIdx.x % BN;
     
    for(int k =0; k < K; k += BK) {
        int A_col = k + threadIdx.x % BK;
        int B_row = k + threadIdx.x / BN;

        As[threadIdx.x] = A[A_row * K + A_col];
        Bs[threadIdx.x] = B[B_row * N + B_col];

        __syncthreads();

        for(int k_offset = 0; k_offset < BK; k_offset += 1) {
            for(int C_row_offset = 0; C_row_offset < TM; C_row_offset+=1) {
                C_tile[C_row_offset] += As[(t_row * TM + C_row_offset)*BK + k_offset] * Bs[k_offset*BN+t_col];
            }
        }

        __syncthreads();
    }

    for(int C_row_offset = 0; C_row_offset < TM; C_row_offset+=1) {
        if((C_block_row+ t_row * TM + C_row_offset) < M && C_col < N) {
            C[(C_block_row+  t_row * TM + C_row_offset)*N + C_col] = C_tile[C_row_offset];
        }
    }
}


// 1D register tiling kernel 的 launch 配置：
// - 一个 block 负责 C 上一个 BM x BN 的输出 tile
// - block 内线程数设置为 BM * BN / TM
// - 当前实现要求该线程数同时满足 A/B tile 的完整装载需求，
//   即 BM * BN / TM = BM * BK = BK * BN
// - grid.x 沿 N 维展开，grid.y 沿 M 维展开
void run_gemm_shared_memory_1d_reg_tiling_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    const int BLOCK_SIZE_M = 64;
    const int BLOCK_SIZE_N = 64;
    const int TM = 8;
    const int BLOCK_SIZE_K = 8;

    const int BLOCKS_along_ROW = CEIL_DIV(N, BLOCK_SIZE_N);
    const int BLOCKS_along_COL = CEIL_DIV(M, BLOCK_SIZE_M);
    
    dim3 block(BLOCK_SIZE_M * BLOCK_SIZE_N / TM);
    dim3 grid(BLOCKS_along_ROW, BLOCKS_along_COL);

    gemm_shared_memory_1d_reg_tiling_f32<BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, TM><<<grid, block>>>(A, B, C, M, N, K);
    check_cuda(cudaGetLastError(), "gemm_shared_memory_1d_reg_tiling_f32 launch");
    check_cuda(cudaDeviceSynchronize(), "gemm_shared_memory_1d_reg_tiling_f32 execution");
}

// 4. 2D register tiling 的 GEMM。
//
// 核心思路：
// - 一个 block 覆盖 C 的 BM x BN tile
// - 每线程计算一个 TM x TN 的输出子块，累加在寄存器中
//
// 线程与输出映射：
// - blockDim.x = BM * BN / (TM * TN)
// - 线程逻辑上组成 [BM / TM, BN / TN] 的二维网格
// - t_row/t_col 确定线程负责的 TM x TN 子块位置
//
// 数据装载映射（循环式分配）：
// - As 为 [BM, BK]，Bs 为 [BK, BN]
// - 线程按 threadIdx.x 顺序循环覆盖 A/B tile 元素：
//   超过一轮后继续按顺序分配，类似 cyclic 分配
//
// 约束：
// - BM % TM == 0，BN % TN == 0
// - THREADS_PER_BLOCK = BM * BN / (TM * TN)
// - THREADS_PER_BLOCK % BK == 0，THREADS_PER_BLOCK % BN == 0
// - 当前实现未处理 K 尾块，隐含 K % BK == 0
template<int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_shared_memory_2d_reg_tiling_f32(
    const float *A, const float *B, float *C,
    int M, int N, int K
) {
    __shared__ float As[BM*BK];
    __shared__ float Bs[BK*BN];

    int THREADS_PER_BLOCK = (BM * BN) / (TM*TN);
    int THREADS_along_ROW_PER_BLOCK = BN / TN;
    // int THREADS_along_COL_PER_BLOCK = BM / TM;

    int t_row = threadIdx.x / THREADS_along_ROW_PER_BLOCK;
    int t_col = threadIdx.x % THREADS_along_ROW_PER_BLOCK;

    int C_block_row = blockIdx.y * BM;
    int C_block_col = blockIdx.x * BN;

    int A_block_row = blockIdx.y * BM;
    int A_row_stride_in_block = THREADS_PER_BLOCK / BK;

    int B_block_col = blockIdx.x * BN;
    int B_row_stride_in_block = THREADS_PER_BLOCK / BN;

    float C_reg_tile[TM*TN] = {0.};
    float A_reg_tile[TM] = {0.};
    float B_reg_tile[TN] = {0.};

    for(int k = 0; k < K; k+=BK) {
        for(int A_row_offset = threadIdx.x / BK; A_row_offset < BM; A_row_offset += A_row_stride_in_block) {
            int A_col_offset = threadIdx.x % BK;
            As[A_row_offset * BK + A_col_offset] = A[(A_block_row+A_row_offset) * K + k + A_col_offset];
        }

        for(int B_row_offset = threadIdx.x / BN; B_row_offset < BK; B_row_offset += B_row_stride_in_block) {
            int B_col_offset = threadIdx.x % BN;
            Bs[B_row_offset*BN + B_col_offset] = B[(k + B_row_offset) * N + B_block_col + B_col_offset];
        }

        __syncthreads();

        for(int k_offset = 0; k_offset < BK; k_offset += 1) {
            for(int i = 0; i < TM; i += 1) {
                A_reg_tile[i] = As[(t_row * TM + i) * BK + k_offset];
            }
            for(int i = 0; i < TN; i += 1) {
                B_reg_tile[i] = Bs[k_offset*BN + t_col*TN+i];
            }

            for(int C_row_offset = 0; C_row_offset < TM; C_row_offset +=1) {
                for(int C_col_offset = 0; C_col_offset < TN; C_col_offset += 1) {
                    C_reg_tile[C_row_offset*TN+C_col_offset] += A_reg_tile[C_row_offset] * B_reg_tile[C_col_offset];
                }
            }
        }

        __syncthreads();
    }

    for(int C_row_offset = 0; C_row_offset < TM; C_row_offset += 1) {
        for(int C_col_offset = 0; C_col_offset < TN; C_col_offset += 1) {
            if((C_block_row + t_row *TM + C_row_offset) < M && (C_block_col + t_col * TN+ C_col_offset) < N) {
                C[(C_block_row +  t_row *TM + C_row_offset) * N + (C_block_col + t_col * TN + C_col_offset)] 
                    = C_reg_tile[C_row_offset * TN + C_col_offset];
            }
        }
    }
}

// 2D register tiling kernel 的 launch 配置：
// - block 内线程数设置为 BM * BN / (TM * TN)
// - grid.x 沿 N 维展开，grid.y 沿 M 维展开
void run_gemm_shared_memory_2d_reg_tiling_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    const int BLOCK_SIZE_M = 128;
    const int BLOCK_SIZE_N = 128;
    const int TM = 8;
    const int TN = 8;
    const int BLOCK_SIZE_K = 8;

    const int BLOCKS_along_ROW = CEIL_DIV(N, BLOCK_SIZE_N);
    const int BLOCKS_along_COL = CEIL_DIV(M, BLOCK_SIZE_M);
    
    dim3 block((BLOCK_SIZE_M * BLOCK_SIZE_N) / (TM*TN));
    dim3 grid(BLOCKS_along_ROW, BLOCKS_along_COL);

    gemm_shared_memory_2d_reg_tiling_f32<BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, TM, TN><<<grid, block>>>(A, B, C, M, N, K);
    check_cuda(cudaGetLastError(), "gemm_shared_memory_2d_reg_tiling_f32 launch");
    check_cuda(cudaDeviceSynchronize(), "gemm_shared_memory_2d_reg_tiling_f32 execution");
}

// 5. 2D register tiling + vectorize 的 GEMM。
//
// 核心思路：
// - 计算组织同 2D reg tiling：每线程负责 TM x TN 子块
// - 装载阶段用 float4 向量化，把 gmem->smem 的搬运做成 4 元素一组
//
// 线程与输出映射：
// - blockDim.x = BM * BN / (TM * TN)
// - 线程逻辑网格为 [BM / TM, BN / TN]
//
// 装载映射（每线程搬 4 个元素）：
// - A: As[BM, BK]，B: Bs[BK, BN]
// - threadIdx.x 顺序循环分配 float4 片段，覆盖整个 A/B tile
//
// 约束：
// - BM % TM == 0，BN % TN == 0
// - BK % 4 == 0，BN % 4 == 0，TN % 4 == 0
// - THREADS_PER_BLOCK = BM * (BK/4) = BK * (BN/4)
// - 当前实现未处理 K 尾块，隐含 K % BK == 0
// - float4 访问需 16-byte 对齐
template<int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_shared_memory_2d_reg_tiling_vectorize_f32(
    const float *A, const float *B, float *C,
    int M, int N, int K
) {

    __shared__ float As[BM*BK];
    __shared__ float Bs[BK*BN];

    // int THREADS_PER_BLOCK = (BM * BN) / (TM*TN);
    int THREADS_along_ROW_PER_BLOCK = BN / TN;
    // int THREADS_along_COL_PER_BLOCK = BM / TM;

    int t_row = threadIdx.x / THREADS_along_ROW_PER_BLOCK;
    int t_col = threadIdx.x % THREADS_along_ROW_PER_BLOCK;

    int C_block_row = blockIdx.y * BM;
    int C_block_col = blockIdx.x * BN;

    int A_block_row = blockIdx.y * BM;
    int B_block_col = blockIdx.x * BN;

    float C_reg_tile[TM*TN] = {0.};
    float A_reg_tile[TM] = {0.};
    float B_reg_tile[TN] = {0.};

    for(int k = 0; k < K; k+=BK) {
        int A_row_offset = threadIdx.x / (BK / 4);
        int A_col_offset = (threadIdx.x % (BK / 4));

        int B_row_offset = threadIdx.x / (BN / 4);
        int B_col_offset = (threadIdx.x % (BN / 4));

        reinterpret_cast<float4*>(&As[A_row_offset * BK + A_col_offset*4])[0]
            = reinterpret_cast<const float4*>(
                &A[(A_block_row + A_row_offset) * K + k + A_col_offset*4]
            )[0];

        reinterpret_cast<float4*>(&Bs[B_row_offset * BN + B_col_offset*4])[0]
            = reinterpret_cast<const float4*>(
                &B[(k + B_row_offset) * N + B_block_col + B_col_offset*4]
            )[0];

        __syncthreads();

        for(int k_offset = 0; k_offset < BK; k_offset += 1) {
            for(int i = 0; i < TM; i += 1) {
                A_reg_tile[i] = As[(t_row * TM + i) * BK + k_offset];
            }
            for(int i = 0; i < TN; i += 1) {
                B_reg_tile[i] = Bs[k_offset*BN + t_col*TN+i];
            }

            for(int C_row_offset = 0; C_row_offset < TM; C_row_offset +=1) {
                for(int C_col_offset = 0; C_col_offset < TN; C_col_offset += 1) {
                    C_reg_tile[C_row_offset*TN+C_col_offset] += A_reg_tile[C_row_offset] * B_reg_tile[C_col_offset];
                }
            }
        }

        __syncthreads();
    }

    for(int C_row_offset = 0; C_row_offset < TM; C_row_offset += 1) {
        for(int C_col_offset = 0; C_col_offset < TN; C_col_offset += 4) {
            if((C_block_row + t_row *TM + C_row_offset) < M && (C_block_col + t_col * TN+ C_col_offset) < N) {
                float4 tmp;
                tmp.x = C_reg_tile[C_row_offset * TN + C_col_offset + 0];
                tmp.y = C_reg_tile[C_row_offset * TN + C_col_offset + 1];
                tmp.z = C_reg_tile[C_row_offset * TN + C_col_offset + 2];
                tmp.w = C_reg_tile[C_row_offset * TN + C_col_offset + 3];
                reinterpret_cast<float4*>(
                    &C[(C_block_row + t_row * TM + C_row_offset) * N +
                       (C_block_col + t_col * TN + C_col_offset)]
                )[0] = tmp;
            }
        }
    }
}
// 2D register tiling + vectorize kernel 的 launch 配置：
// - block 内线程数设置为 BM * BN / (TM * TN)
// - 当前参数选择为 BM = 64, BN = 64, BK = 16, TM = 4, TN = 4
// - 因而 block 内共有 256 个线程，恰好对应
//   A tile: 64 * (16 / 4) = 256 个 float4 装载单元
//   B tile: 16 * (64 / 4) = 256 个 float4 装载单元
// - grid.x 沿 N 维展开，grid.y 沿 M 维展开
void run_gemm_shared_memory_2d_reg_tiling_vectorize_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    const int BLOCK_SIZE_M = 128;
    const int BLOCK_SIZE_N = 128;
    const int TM = 8;
    const int TN = 8;
    const int BLOCK_SIZE_K = 8;

    const int BLOCKS_along_ROW = CEIL_DIV(N, BLOCK_SIZE_N);
    const int BLOCKS_along_COL = CEIL_DIV(M, BLOCK_SIZE_M);
    
    dim3 block((BLOCK_SIZE_M * BLOCK_SIZE_N) / (TM*TN));
    dim3 grid(BLOCKS_along_ROW, BLOCKS_along_COL);

    gemm_shared_memory_2d_reg_tiling_vectorize_f32<BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, TM, TN><<<grid, block>>>(A, B, C, M, N, K);
    check_cuda(cudaGetLastError(), "gemm_shared_memory_2d_reg_tiling_vectorize_f32 launch");
    check_cuda(cudaDeviceSynchronize(), "gemm_shared_memory_2d_reg_tiling_vectorize_f32 execution");
}




// template<int BM, int BN, int BK, int TM, int TN, int GROUP_NUM=4>
// __global__ void gemm_shared_memory_2d_reg_tiling_vectorize_nobankconflict_f32(
//     const float *A, const float *B, float *C,
//     int M, int N, int K
// ) {

//     static_assert(TN % GROUP_NUM == 0, "TN must be a multiply of GROUP_SIZE");

//     __shared__ float As[BK*BM];
//     __shared__ float Bs[BK*BN];

//     // int THREADS_PER_BLOCK = (BM * BN) / (TM*TN);
//     int THREADS_along_ROW_PER_BLOCK = BN / TN;
//     // int THREADS_along_COL_PER_BLOCK = BM / TM;

//     int t_row = threadIdx.x / THREADS_along_ROW_PER_BLOCK;
//     int t_col = threadIdx.x % THREADS_along_ROW_PER_BLOCK;

//     int C_row_base = blockIdx.y * BM;
//     int C_col_base = blockIdx.x * BN;

//     int A_row_base = blockIdx.y * BM;
//     int B_col_base = blockIdx.x * BN;

//     float C_tile[GROUP_NUM][TM*(TN/GROUP_NUM)] = {0.};
//     float A_tile[TM] = {0.};
//     float B_tile[GROUP_NUM][TN/GROUP_NUM] = {0.};

//     for(int k = 0; k < K; k+=BK) {
//         int A_row_offset = threadIdx.x / (BK / 4);
//         int A_col_offset = (threadIdx.x % (BK / 4));

//         int B_row_offset = threadIdx.x / (BN / 4);
//         int B_col_offset = (threadIdx.x % (BN / 4));



//         float4 tmp = reinterpret_cast<const float4*>(
//                 &A[(A_row_base + A_row_offset) * K + k + A_col_offset*4]
//             )[0];
        
//         As[(A_col_offset*4+0)*BM + A_row_offset] = tmp.x;
//         As[(A_col_offset*4+1)*BM + A_row_offset] = tmp.y;
//         As[(A_col_offset*4+2)*BM + A_row_offset] = tmp.z;
//         As[(A_col_offset*4+3)*BM + A_row_offset] = tmp.w;


//         reinterpret_cast<float4*>(&Bs[B_row_offset * BN + B_col_offset*4])[0]
//             = reinterpret_cast<const float4*>(
//                 &B[(k + B_row_offset) * N + B_col_base + B_col_offset*4]
//             )[0];

//         __syncthreads();

//         for(int k_offset = 0; k_offset < BK; k_offset += 1) {
//             for(int i = 0; i < TM; i += 1) {
//                 A_tile[i] = As[k_offset * BM + t_row * TM + i];
//             }
//             for(int group_idx = 0; group_idx < GROUP_NUM; group_idx += 1) {
//                 for(int group_offset = 0; group_offset < TN/GROUP_NUM; group_offset += 1) {
//                     B_tile[group_idx][group_offset] = Bs[k_offset*BN + group_idx * (BN/GROUP_NUM) + t_col * (TN/GROUP_NUM) + group_offset];
//                 }
//             }

//             for(int C_row_offset = 0; C_row_offset < TM; C_row_offset +=1) {
//                 for(int group_idx = 0; group_idx < GROUP_NUM; group_idx += 1) {
//                     for(int group_offset = 0; group_offset < TN/GROUP_NUM; group_offset += 1) {
//                         C_tile[group_idx][C_row_offset * (TN/ GROUP_NUM) + group_offset]
//                             += A_tile[C_row_offset] * B_tile[group_idx][group_offset];
//                     }
//                 } 
//             }
//         }

//         __syncthreads();
//     }

//     for(int C_row_offset = 0; C_row_offset < TM; C_row_offset += 1) {
//         for(int group_idx = 0; group_idx < GROUP_NUM; group_idx += 1) {
//             for(int group_offset = 0; group_offset < TN/GROUP_NUM; group_offset += 1) {
//                 int C_col = C_col_base + group_idx * (BN / GROUP_NUM) + t_col * (TN / GROUP_NUM) + group_offset;
//                 C[(C_row_base + t_row * TM + C_row_offset) * N + C_col]
//                     = C_tile[group_idx][C_row_offset*(TN/GROUP_NUM)+group_offset];
//             }
//         }
//     }
// }


template<int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_shared_memory_2d_reg_tiling_vectorize_nobankconflict_f32(
    const float *A, const float *B, float *C,
    int M, int N, int K
) {

    __shared__ float As[BK*BM];
    __shared__ float Bs[BK*BN];

    // int THREADS_PER_BLOCK = (BM * BN) / (TM*TN);
    int THREADS_along_ROW_PER_BLOCK = BN / TN;
    // int THREADS_along_COL_PER_BLOCK = BM / TM;

    int t_row = threadIdx.x / THREADS_along_ROW_PER_BLOCK;
    int t_col = threadIdx.x % THREADS_along_ROW_PER_BLOCK;

    int C_block_row = blockIdx.y * BM;
    int C_block_col = blockIdx.x * BN;

    int A_block_row = blockIdx.y * BM;
    int B_block_col = blockIdx.x * BN;

    float C_reg_tile[TM*TN] = {0.};
    float A_reg_tile[TM] = {0.};
    float B_reg_tile[TN] = {0.};

    for(int k = 0; k < K; k+=BK) {
        int A_row_offset = threadIdx.x / (BK / 4);
        int A_col_offset = (threadIdx.x % (BK / 4)) * 4;

        int B_row_offset = threadIdx.x / (BN / 4);
        int B_col_offset = (threadIdx.x % (BN / 4));



        float4 tmp = reinterpret_cast<const float4*>(
                &A[(A_block_row + A_row_offset) * K + k + A_col_offset]
            )[0];
        
        As[(A_col_offset+0)*BM + A_row_offset] = tmp.x;
        As[(A_col_offset+1)*BM + A_row_offset] = tmp.y;
        As[(A_col_offset+2)*BM + A_row_offset] = tmp.z;
        As[(A_col_offset+3)*BM + A_row_offset] = tmp.w;

        tmp = reinterpret_cast<const float4*>(
                &B[(k + B_row_offset) * N + B_block_col + B_col_offset*4]
            )[0];

        Bs[((B_col_offset % 2) * 4 + B_row_offset * 8 + 0) * 16 + B_col_offset / 2] = tmp.x;
        Bs[((B_col_offset % 2) * 4 + B_row_offset * 8 + 1) * 16 + B_col_offset / 2] = tmp.y;
        Bs[((B_col_offset % 2) * 4 + B_row_offset * 8 + 2) * 16 + B_col_offset / 2] = tmp.z;
        Bs[((B_col_offset % 2) * 4 + B_row_offset * 8 + 3) * 16 + B_col_offset / 2] = tmp.w;

        __syncthreads();

        for(int k_offset = 0; k_offset < BK; k_offset += 1) {
            for(int i = 0; i < TM; i += 1) {
                A_reg_tile[i] = As[k_offset * BM + t_row * TM + i];
            }
            for(int i = 0; i < TN; i += 1) {
                B_reg_tile[i] = Bs[(k_offset*8+i)*16 + t_col];
            }

            for(int C_row_offset = 0; C_row_offset < TM; C_row_offset +=1) {
                for(int C_col_offset = 0; C_col_offset < TN; C_col_offset += 1) {
                    C_reg_tile[C_row_offset*TN+C_col_offset] += A_reg_tile[C_row_offset] * B_reg_tile[C_col_offset];
                }
            }
        }

        __syncthreads();
    }

    for(int C_row_offset = 0; C_row_offset < TM; C_row_offset += 1) {
        for(int C_col_offset = 0; C_col_offset < TN; C_col_offset += 4) {
            if((C_block_row + t_row *TM + C_row_offset) < M && (C_block_col + t_col * TN+ C_col_offset) < N) {
                float4 tmp;
                tmp.x = C_reg_tile[C_row_offset * TN + C_col_offset + 0];
                tmp.y = C_reg_tile[C_row_offset * TN + C_col_offset + 1];
                tmp.z = C_reg_tile[C_row_offset * TN + C_col_offset + 2];
                tmp.w = C_reg_tile[C_row_offset * TN + C_col_offset + 3];
                reinterpret_cast<float4*>(
                    &C[(C_block_row + t_row * TM + C_row_offset) * N +
                       (C_block_col + t_col * TN + C_col_offset)]
                )[0] = tmp;
            }
        }
    }
}

void run_gemm_shared_memory_2d_reg_tiling_vectorize_nobankconflict_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    const int BLOCK_SIZE_M = 128;
    const int BLOCK_SIZE_N = 128;
    const int TM = 8;
    const int TN = 8;
    const int BLOCK_SIZE_K = 8;

    const int BLOCKS_along_ROW = CEIL_DIV(N, BLOCK_SIZE_N);
    const int BLOCKS_along_COL = CEIL_DIV(M, BLOCK_SIZE_M);
    
    dim3 block((BLOCK_SIZE_M * BLOCK_SIZE_N) / (TM*TN));
    dim3 grid(BLOCKS_along_ROW, BLOCKS_along_COL);

    gemm_shared_memory_2d_reg_tiling_vectorize_nobankconflict_f32<BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, TM, TN><<<grid, block>>>(A, B, C, M, N, K);
    check_cuda(cudaGetLastError(), "gemm_shared_memory_2d_reg_tiling_vectorize_nobankconflict_f32 launch");
    check_cuda(cudaDeviceSynchronize(), "gemm_shared_memory_2d_reg_tiling_vectorize_nobankconflict_f32 execution");
}


template<int BM, int BN, int BK, int TM, int TN, int GROUP_NUM=4>
__global__ void gemm_shared_memory_2d_reg_tiling_vectorize_nobankconflict_double_buffer_f32(
    const float *A, const float *B, float *C,
    int M, int N, int K
) {

    __shared__ float As[2][BK * BM];
    __shared__ float Bs[2][BK * BN];

    int THREADS_along_ROW_PER_BLOCK = BN / TN;

    int t_row = threadIdx.x / THREADS_along_ROW_PER_BLOCK;
    int t_col = threadIdx.x % THREADS_along_ROW_PER_BLOCK;

    int C_block_row = blockIdx.y * BM;
    int C_block_col = blockIdx.x * BN;

    int A_block_row = blockIdx.y * BM;
    int B_block_col = blockIdx.x * BN;

    float C_reg_tile[TM * TN] = {0.0f};
    float A_reg_tile[TM];
    float B_reg_tile[TN];

    int A_row_offset = threadIdx.x / (BK / 4);
    int A_col_offset = (threadIdx.x % (BK / 4)) * 4;

    int B_row_offset = threadIdx.x / (BN / 4);
    int B_col_offset = (threadIdx.x % (BN / 4));

    int write_stage = 0;

    {
        float4 tmpA = reinterpret_cast<const float4*>(
            &A[(A_block_row + A_row_offset) * K + 0 + A_col_offset]
        )[0];

        As[write_stage][(A_col_offset + 0) * BM + A_row_offset] = tmpA.x;
        As[write_stage][(A_col_offset + 1) * BM + A_row_offset] = tmpA.y;
        As[write_stage][(A_col_offset + 2) * BM + A_row_offset] = tmpA.z;
        As[write_stage][(A_col_offset + 3) * BM + A_row_offset] = tmpA.w;

        float4 tmpB = reinterpret_cast<const float4*>(
            &B[(0 + B_row_offset) * N + B_block_col + B_col_offset * 4]
        )[0];

        Bs[write_stage][((B_col_offset % 2) * 4 + B_row_offset * 8 + 0) * 16 + B_col_offset / 2] = tmpB.x;
        Bs[write_stage][((B_col_offset % 2) * 4 + B_row_offset * 8 + 1) * 16 + B_col_offset / 2] = tmpB.y;
        Bs[write_stage][((B_col_offset % 2) * 4 + B_row_offset * 8 + 2) * 16 + B_col_offset / 2] = tmpB.z;
        Bs[write_stage][((B_col_offset % 2) * 4 + B_row_offset * 8 + 3) * 16 + B_col_offset / 2] = tmpB.w;
    }

    __syncthreads();

    for (int k = 0; k < K; k += BK) {

        int read_stage = write_stage;
        int next_stage = write_stage ^ 1;

        if (k + BK < K) {

            float4 tmpA = reinterpret_cast<const float4*>(
                &A[(A_block_row + A_row_offset) * K + (k + BK) + A_col_offset]
            )[0];

            As[next_stage][(A_col_offset + 0) * BM + A_row_offset] = tmpA.x;
            As[next_stage][(A_col_offset + 1) * BM + A_row_offset] = tmpA.y;
            As[next_stage][(A_col_offset + 2) * BM + A_row_offset] = tmpA.z;
            As[next_stage][(A_col_offset + 3) * BM + A_row_offset] = tmpA.w;

            float4 tmpB = reinterpret_cast<const float4*>(
                &B[(k + BK + B_row_offset) * N + B_block_col + B_col_offset * 4]
            )[0];

            Bs[next_stage][((B_col_offset % 2) * 4 + B_row_offset * 8 + 0) * 16 + B_col_offset / 2] = tmpB.x;
            Bs[next_stage][((B_col_offset % 2) * 4 + B_row_offset * 8 + 1) * 16 + B_col_offset / 2] = tmpB.y;
            Bs[next_stage][((B_col_offset % 2) * 4 + B_row_offset * 8 + 2) * 16 + B_col_offset / 2] = tmpB.z;
            Bs[next_stage][((B_col_offset % 2) * 4 + B_row_offset * 8 + 3) * 16 + B_col_offset / 2] = tmpB.w;
        }

        for (int k_offset = 0; k_offset < BK; k_offset+=1) {
            for (int i = 0; i < TM; ++i) {
                A_reg_tile[i] = As[read_stage][k_offset * BM + t_row * TM + i];
            }

            for (int i = 0; i < TN; ++i) {
                B_reg_tile[i] = Bs[read_stage][(k_offset * 8 + i) * 16 + t_col];
            }

            for (int i = 0; i < TM; ++i) {
                for (int j = 0; j < TN; ++j) {
                    C_reg_tile[i * TN + j] += A_reg_tile[i] * B_reg_tile[j];
                }
            }
        }

        __syncthreads();  

        write_stage ^= 1;
    }


    for(int C_row_offset = 0; C_row_offset < TM; C_row_offset += 1) {
        for(int C_col_offset = 0; C_col_offset < TN; C_col_offset += 4) {
            if((C_block_row + t_row *TM + C_row_offset) < M && (C_block_col + t_col * TN+ C_col_offset) < N) {
                float4 tmp;
                tmp.x = C_reg_tile[C_row_offset * TN + C_col_offset + 0];
                tmp.y = C_reg_tile[C_row_offset * TN + C_col_offset + 1];
                tmp.z = C_reg_tile[C_row_offset * TN + C_col_offset + 2];
                tmp.w = C_reg_tile[C_row_offset * TN + C_col_offset + 3];
                reinterpret_cast<float4*>(
                    &C[(C_block_row + t_row * TM + C_row_offset) * N +
                       (C_block_col + t_col * TN + C_col_offset)]
                )[0] = tmp;
            }
        }
    }
}

void run_gemm_shared_memory_2d_reg_tiling_vectorize_nobankconflict_double_buffer_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    const int BLOCK_SIZE_M = 128;
    const int BLOCK_SIZE_N = 128;
    const int TM = 8;
    const int TN = 8;
    const int BLOCK_SIZE_K = 8;

    const int BLOCKS_along_ROW = CEIL_DIV(N, BLOCK_SIZE_N);
    const int BLOCKS_along_COL = CEIL_DIV(M, BLOCK_SIZE_M);
    
    dim3 block((BLOCK_SIZE_M * BLOCK_SIZE_N) / (TM*TN));
    dim3 grid(BLOCKS_along_ROW, BLOCKS_along_COL);

    gemm_shared_memory_2d_reg_tiling_vectorize_nobankconflict_double_buffer_f32<BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, TM, TN><<<grid, block>>>(A, B, C, M, N, K);
    check_cuda(cudaGetLastError(), "gemm_shared_memory_2d_reg_tiling_vectorize_nobankconflict_double_buffer_f32 launch");
    check_cuda(cudaDeviceSynchronize(), "gemm_shared_memory_2d_reg_tiling_vectorize_nobankconflict_double_buffer_f32 execution");
}


// 8. cuBLAS GEMM
// - 直接调用 cuBLAS，不编写额外 CUDA kernel
// - 行主序映射为 C^T = B^T * A^T（cuBLAS 默认列主序）
void run_gemm_cublas_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    cublasHandle_t handle;
    check_cublas(cublasCreate(&handle), "cublasCreate");

    const float alpha = 1.0f;
    const float beta = 0.0f;

    check_cublas(
        cublasSgemm(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            N,
            M,
            K,
            &alpha,
            B,
            N,
            A,
            K,
            &beta,
            C,
            N
        ),
        "cublasSgemm"
    );

    check_cuda(cudaDeviceSynchronize(), "run_gemm_cublas_f32 execution");
    check_cublas(cublasDestroy(handle), "cublasDestroy");
}

// 9. cuBLAS GEMM Ex
// - 同样使用 C^T = B^T * A^T 的行主序映射
// - A/B 为 half，便于走 Tensor Core 路径（需配合 math mode / algo）
void run_gemm_cublas_ex_f16(const half* A, const half* B, float* C, int M, int N, int K) {
    cublasHandle_t handle;
    check_cublas(cublasCreate(&handle), "cublasCreate");

    const float alpha = 1.0f;
    const float beta = 0.0f;

    check_cublas(
        cublasSgemmEx(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            N,
            M,
            K,
            &alpha,
            B,
            CUDA_R_16F,
            N,
            A,
            CUDA_R_16F,
            K,
            &beta,
            C,
            CUDA_R_32F,
            N
        ),
        "cublasSgemmEx"
    );

    check_cuda(cudaDeviceSynchronize(), "run_gemm_cublas_ex_f32 execution");
    check_cublas(cublasDestroy(handle), "cublasDestroy");
}

// 10. Tensor Core WMMA（FP16 输入，FP32 累加）。
// - block 内按 warp 组织，使用 WMMA fragment 做矩阵乘加
// - A/B 先搬到 shared memory，再由各 warp 加载 fragment 计算
template<int WMMA_M, int WMMA_N, int WMMA_K, int WARPS_M, int WARPS_N, int FRAG_M, int FRAG_N>
__global__ void gemm_tensor_core_wmma_f16(
    const half* A, const half* B, float* C,
    int M, int N, int K
) {
    using namespace nvcuda;

    constexpr int BM = WARPS_M * FRAG_M * WMMA_M;
    constexpr int BN = WARPS_N * FRAG_N * WMMA_N;

    __shared__ half As[BM][WMMA_K];
    __shared__ half Bs[WMMA_K][BN];

    int warp_id = threadIdx.x / warpSize;
    // int land_id = threadIdx.x % warpSize;

    int warp_m = warp_id / WARPS_N;
    int warp_n = warp_id % WARPS_N;

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[FRAG_M];
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[FRAG_N];
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag[FRAG_M][FRAG_N];

    #pragma unroll
    for (int i = 0; i < FRAG_M; ++i) {
        #pragma unroll
        for (int j = 0; j < FRAG_N; ++j) {
            wmma::fill_fragment(c_frag[i][j], 0.0f);
        }
    }

    for(int k = 0; k < K; k+=WMMA_K) {
        for (int idx = threadIdx.x; idx < BM * WMMA_K; idx += blockDim.x) {
            int r = idx / WMMA_K;
            int c = idx % WMMA_K;

            As[r][c] = A[(blockIdx.y * BM + r) * K + (k + c)];
        }

        for (int idx = threadIdx.x; idx < WMMA_K * BN; idx += blockDim.x) {
            int r = idx / BN;
            int c = idx % BN;

            Bs[r][c] = B[(k + r) * N + (blockIdx.x * BN + c)];
        }

        __syncthreads();

        #pragma unroll
        for (int i = 0; i < FRAG_M; ++i) {
            const half* A_frag_ptr =
                &As[warp_m * FRAG_M * WMMA_M + i * WMMA_M][0];
            wmma::load_matrix_sync(a_frag[i], A_frag_ptr, WMMA_K);
        }

        #pragma unroll
        for (int j = 0; j < FRAG_N; ++j) {
            const half* B_frag_ptr =
                &Bs[0][warp_n * FRAG_N * WMMA_N + j * WMMA_N];
            wmma::load_matrix_sync(b_frag[j], B_frag_ptr, BN);
        }

        #pragma unroll
        for (int i = 0; i < FRAG_M; ++i) {
            #pragma unroll
            for (int j = 0; j < FRAG_N; ++j) {
                wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < FRAG_M; ++i) {
        #pragma unroll
        for (int j = 0; j < FRAG_N; ++j) {
            
            int C_row = blockIdx.y * BM + warp_m * FRAG_M * WMMA_M + i*WMMA_M;
            int C_col = blockIdx.x * BN + warp_n * FRAG_N * WMMA_N + j*WMMA_N;

            float *C_ptr = C + C_row * N + C_col;
            wmma::store_matrix_sync(C_ptr, c_frag[i][j], N, wmma::mem_row_major);
        }
    }
}
// 10. 启动 WMMA Tensor Core kernel（FP16 输入，FP32 累加）。
// - 选择固定 WMMA tile 与 warp 组织参数
// - 负责配置 grid/block 并调用 gemm_tensor_core_wmma_f16
void run_gemm_tensor_core_wmma_f16(const half* A, const half* B, float* C, int M, int N, int K) {
    const int WMMA_M = 16;
    const int WMMA_N = 16;
    const int WMMA_K = 16;

    const int FRAG_M = 2;
    const int FRAG_N = 2;

    const int WARPS_M = 4;
    const int WARPS_N = 4;
    const int WARPS_PER_BLOCK = WARPS_M * WARPS_N;
    const int THREADS_PER_BLOCK = 32 * WARPS_PER_BLOCK;

    const int BM = WARPS_M * FRAG_M * WMMA_M;
    const int BN = WARPS_N * FRAG_N * WMMA_N;

    dim3 block(THREADS_PER_BLOCK);
    dim3 grid(CEIL_DIV(N, BN), CEIL_DIV(M, BM));

    gemm_tensor_core_wmma_f16<WMMA_M, WMMA_N, WMMA_K, WARPS_M, WARPS_N, FRAG_M, FRAG_N><<<grid, block>>>(A, B, C, M, N, K);

    check_cuda(cudaGetLastError(), "gemm_tensor_core_wmma_f32 launch");
    check_cuda(cudaDeviceSynchronize(), "gemm_tensor_core_wmma_f32 execution");
}


void launch_gemm_f32(
    const float* A,
    const float* B,
    float* C,
    const half* half_A,
    const half* half_B,
    int M,
    int N,
    int K,
    int impl
) {
    switch (impl) {
        case kNaive:
            run_gemm_naive_f32(A, B, C, M, N, K);
            break;
        case kNaiveReorder:
            run_gemm_naive_reorder_f32(A, B, C, M, N, K);
            break;
        case kSharedMemory:
            run_gemm_shared_memory_f32(A, B, C, M, N, K);
            break;
        case kSharedMemory1DRegTiling:
            run_gemm_shared_memory_1d_reg_tiling_f32(A, B, C, M, N, K);
            break;
        case kSharedMemory2DRegTiling:
            run_gemm_shared_memory_2d_reg_tiling_f32(A, B, C, M, N, K);
            break;
        case kSharedMemory2dRegTilingVectorize:
            run_gemm_shared_memory_2d_reg_tiling_vectorize_f32(A, B, C, M, N, K);
            break;
        case kSharedMemory2dRegTilingVectorizeNoBankConflict:
            run_gemm_shared_memory_2d_reg_tiling_vectorize_nobankconflict_f32(A, B, C, M, N, K);
            break;
        case kSharedMemory2dRegTilingVectorizeNoBankConflictDoubleBuffer:
            run_gemm_shared_memory_2d_reg_tiling_vectorize_nobankconflict_double_buffer_f32(A, B, C, M, N, K);
            break;
        case kCublas:
            run_gemm_cublas_f32(A, B, C, M, N, K);
            break;
        case kCublasEx:
            run_gemm_cublas_ex_f16(half_A, half_B, C, M, N, K);
            break;
        case kTensorCore:
            run_gemm_tensor_core_wmma_f16(half_A, half_B, C, M, N, K);
            break;
        default:
            fprintf(stderr, "Unknown GEMM impl: %d\n", impl);
            exit(EXIT_FAILURE);
    }
}
