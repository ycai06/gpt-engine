#include <cuda_runtime.h>
#include <cmath>

namespace {
constexpr unsigned mask = 0xffffffff;
__device__ float sum_lanes(float x) {
    for (int offset = 16; offset; offset /= 2)
        x += __shfl_down_sync(mask, x, offset);
    return __shfl_sync(mask, x, 0);
}

__global__ void gelu_grad(const float* x, const float* dy, float* dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float a = x[i];
        dx[i] = dy[i] * (0.5f * (1 + erff(a * 0.70710678118f))
                         + a * expf(-0.5f*a*a) * 0.3989422804f);
    }
}

// A warp computes one row. Store each row's affine-weight contribution for
// a deterministic sum across rows; no gradients are accumulated with atomics.
__global__ void norm_grad(const float* x, const float* w, const float* dy,
                          float* dx, float* dw_rows, int rows, int width, float eps) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    int base = row * width;
    float sum = 0;
    for (int c = lane; c < width; c += 32) sum += x[base+c];
    float mean = sum_lanes(sum) / width;
    float squares = 0;
    for (int c = lane; c < width; c += 32) {
        float centered = x[base+c] - mean;
        squares += centered * centered;
    }
    float inv = rsqrtf(sum_lanes(squares) / width + eps);
    float g_sum = 0, gx_sum = 0;
    for (int c = lane; c < width; c += 32) {
        float normalized = (x[base+c] - mean) * inv;
        float g = dy[base+c] * w[c];
        g_sum += g;
        gx_sum += g * normalized;
        dw_rows[base+c] = dy[base+c] * normalized;
    }
    float g_mean = sum_lanes(g_sum) / width, gx_mean = sum_lanes(gx_sum) / width;
    for (int c = lane; c < width; c += 32) {
        float normalized = (x[base+c] - mean) * inv;
        dx[base+c] = inv * (dy[base+c]*w[c] - g_mean - normalized*gx_mean);
    }
}

// Reconstruct probabilities from unscaled QK scores or differentiate the
// softmax using those probabilities. The score gradient includes 1/sqrt(D).
template<bool backward>
__global__ void causal_row(const float* input, const float* upstream, float* out,
                           int rows, int time, float scale) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    int last = row % time, base = row * time;
    float total = 0, maximum = -INFINITY;
    if constexpr (!backward) {
        for (int j = lane; j <= last; j += 32) maximum = fmaxf(maximum,input[base+j]*scale);
        for (int offset = 16; offset; offset /= 2)
            maximum = fmaxf(maximum,__shfl_down_sync(mask,maximum,offset));
        maximum = __shfl_sync(mask,maximum,0);
    }
    for (int j = lane; j <= last; j += 32) {
        if constexpr (backward) total += input[base+j]*upstream[base+j];
        else total += expf(input[base+j]*scale - maximum);
    }
    total = sum_lanes(total);
    for (int j = lane; j < time; j += 32) {
        float v = 0;
        if (j <= last) {
            if constexpr (backward) v = scale * input[base+j]*(upstream[base+j]-total);
            else v = expf(input[base+j]*scale-maximum)/total;
        }
        out[base+j] = v;
    }
}
}
extern "C" int launch_gelu_grad(const float* x,const float* dy,float* dx,int n,cudaStream_t s) {
    gelu_grad<<<(n+255)/256,256,0,s>>>(x,dy,dx,n);
    return cudaGetLastError();
}
extern "C" int launch_norm_grad(const float* x,const float* w,const float* dy,float* dx,
                                float* dw,int rows,int width,float eps,cudaStream_t s) {
    norm_grad<<<(rows+3)/4,128,0,s>>>(x,w,dy,dx,dw,rows,width,eps);
    return cudaGetLastError();
}
extern "C" int launch_probs(const float* x,float* p,int rows,int time,float scale,cudaStream_t s) {
    causal_row<false><<<(rows+3)/4,128,0,s>>>(x,nullptr,p,rows,time,scale);
    return cudaGetLastError();
}
extern "C" int launch_score_grad(const float* p,const float* dp,float* ds,int rows,int time,float scale,cudaStream_t s) {
    causal_row<true><<<(rows+3)/4,128,0,s>>>(p,dp,ds,rows,time,scale);
    return cudaGetLastError();
}
