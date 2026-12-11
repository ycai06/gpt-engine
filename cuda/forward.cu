// Forward-only FP32 kernels. All launches use the caller's current CUDA stream.
#include <cuda_runtime.h>
#include <cmath>

constexpr unsigned FULL_WARP = 0xffffffffu;
__device__ float warp_sum(float value) {
    for (int offset = 16; offset; offset /= 2)
        value += __shfl_down_sync(FULL_WARP, value, offset);
    return __shfl_sync(FULL_WARP, value, 0);
}

// One warp per row. A second pass around the mean avoids E[x*x] - E[x]^2.
__global__ void layer_norm(const float* x, const float* weight, const float* bias,
                           float* out, int rows, int width, float eps) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    x += row * width;
    out += row * width;
    float total = 0;
    for (int col = lane; col < width; col += 32) total += x[col];
    float mean = warp_sum(total) / width;
    float squared = 0;
    for (int col = lane; col < width; col += 32) {
        float delta = x[col] - mean;
        squared += delta * delta;
    }
    float inverse_std = rsqrtf(warp_sum(squared) / width + eps);
    for (int col = lane; col < width; col += 32)
        out[col] = (x[col] - mean) * inverse_std * weight[col] + bias[col];
}

__global__ void gelu(const float* x, float* out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.7071067811865475f));
}

// Contiguous [batch, head, time, channel]. Each warp owns a query. Online
// softmax keeps a running maximum and rescales both numerator and denominator.
__global__ void attention(const float* q, const float* k, const float* v,
                          float* out, int rows, int time, int width) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    int position = row % time;
    int base = (row - position) * width;
    float query[4] = {}, numerator[4] = {};
    for (int n = 0; lane + 32*n < width; ++n)
        query[n] = q[row * width + lane + 32*n];
    float maximum = -INFINITY, denominator = 0;
    for (int t = 0; t <= position; ++t) {
        int key = base + t * width;
        float dot = 0;
        for (int n = 0; lane + 32*n < width; ++n)
            dot += query[n] * k[key + lane + 32*n];
        float score = warp_sum(dot) * rsqrtf(float(width));
        float next = fmaxf(maximum, score);
        float old_scale = expf(maximum - next), new_scale = expf(score - next);
        denominator = denominator * old_scale + new_scale;
        for (int n = 0; lane + 32*n < width; ++n)
            numerator[n] = numerator[n] * old_scale + new_scale * v[key + lane + 32*n];
        maximum = next;
    }
    for (int n = 0; lane + 32*n < width; ++n)
        out[row * width + lane + 32*n] = numerator[n] / denominator;
}

extern "C" int launch_norm(const float* x, const float* w, const float* b, float* out,
                           int rows, int width, float eps, cudaStream_t stream) {
    layer_norm<<<(rows+3)/4,128,0,stream>>>(x,w,b,out,rows,width,eps);
    return cudaGetLastError();
}
extern "C" int launch_gelu(const float* x, float* out, int size, cudaStream_t stream) {
    gelu<<<(size+255)/256,256,0,stream>>>(x,out,size);
    return cudaGetLastError();
}
extern "C" int launch_attention(const float* q,const float* k,const float* v,float* out,
                                int rows,int time,int width,cudaStream_t stream) {
    attention<<<(rows+3)/4,128,0,stream>>>(q,k,v,out,rows,time,width);
    return cudaGetLastError();
}
