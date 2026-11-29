// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Device-only packed sequence validation. A single CTA produces status before
// dependent kernels on the same stream. Invalid content cannot reach addressing.
// status bits: 1 endpoint/range, 2 decreasing offsets, 4 max length exceeded.
// On error all caller-supplied packed outputs are zeroed; LSE uses the existing
// empty-row sentinel. Valid input takes no output-clear pass.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stddef.h>

namespace {
__global__ void validate_varlen_v03(
    const int32_t* cq,const int32_t* ck,int B,int tq,int tk,int mq,int mk,
    int32_t* status,uint8_t* z0,size_t n0,uint8_t* z1,size_t n1,uint8_t* z2,size_t n2,
    float* lse,size_t nlse) {
    const int tid=threadIdx.x;
    int bad=0;
    if(tid==0 && (cq[0]!=0||ck[0]!=0||cq[B]!=tq||ck[B]!=tk)) bad|=1;
    for(int b=tid;b<B;b+=256) {
        const int q0=cq[b],q1=cq[b+1],k0=ck[b],k1=ck[b+1];
        if(q0<0||q1<0||q0>tq||q1>tq||k0<0||k1<0||k0>tk||k1>tk) bad|=1;
        if(q1<q0||k1<k0) bad|=2;
        // Widen before subtraction, including malicious INT_MIN/MAX values.
        if(static_cast<int64_t>(q1)-q0>mq||static_cast<int64_t>(k1)-k0>mk) bad|=4;
    }
    #pragma unroll
    for(int sh=16;sh>0;sh>>=1)bad|=__shfl_xor(bad,sh,32);
    __shared__ int parts[8];
    if((tid&31)==0)parts[tid>>5]=bad;
    __syncthreads();
    if(tid==0) {
        int total=0;
        #pragma unroll
        for(int i=0;i<8;++i)total|=parts[i];
        parts[0]=total;*status=total;
    }
    __syncthreads();
    if(parts[0]==0)return;
    for(size_t i=tid;i<n0;i+=256)z0[i]=0;
    for(size_t i=tid;i<n1;i+=256)z1[i]=0;
    for(size_t i=tid;i<n2;i+=256)z2[i]=0;
    for(size_t i=tid;i<nlse;i+=256)lse[i]=1.0e30f;
}
}
extern "C" int rdna2_validate_varlen_launch(
    const int32_t* cu_q,const int32_t* cu_k,int B,int total_q,int total_k,
    int max_q,int max_k,int32_t* status,
    void* zero0,size_t bytes0,void* zero1,size_t bytes1,void* zero2,size_t bytes2,
    float* lse,size_t lse_count,void* stream) {
    if(!cu_q||!cu_k||!status||B<=0||B>65535||total_q<0||total_k<0||max_q<0||max_k<0)return -1;
    if((bytes0&&!zero0)||(bytes1&&!zero1)||(bytes2&&!zero2)||(lse_count&&!lse))return -2;
    hipLaunchKernelGGL(validate_varlen_v03,dim3(1),dim3(256),0,static_cast<hipStream_t>(stream),
        cu_q,cu_k,B,total_q,total_k,max_q,max_k,status,
        static_cast<uint8_t*>(zero0),bytes0,static_cast<uint8_t*>(zero1),bytes1,
        static_cast<uint8_t*>(zero2),bytes2,lse,lse_count);
    return static_cast<int>(hipGetLastError());
}
