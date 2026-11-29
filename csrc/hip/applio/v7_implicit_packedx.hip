// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Last V7 implicit experiment: pack channel pairs in X once, without im2col.
// Workspace sizes: wpack=CI*CO*R FP16 elements, xpack=B*K*T FP16 elements,
// where K is CI for forward and CO for dX. Both pack launches are per call.
// Include after the main half2/dot2/grid helpers, before the main extern block.

template<bool DX>
__global__ void v7_px_pack_weights(
    const __half* __restrict__ w, half2_t* __restrict__ packed,
    int CI, int CO, int R)
{
    const int M=DX?CI:CO, K=DX?CO:CI;
    const int q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=R*(K/2)*M) return;
    const int m=q%M, pair=(q/M)%(K/2), r=q/(M*(K/2));
    if constexpr(DX)
        packed[q]=make_h2(w[(static_cast<size_t>(2*pair)*CI+m)*R+r],
                          w[(static_cast<size_t>(2*pair+1)*CI+m)*R+r]);
    else
        packed[q]=make_h2(w[(static_cast<size_t>(m)*CI+2*pair)*R+r],
                          w[(static_cast<size_t>(m)*CI+2*pair+1)*R+r]);
}

__global__ void v7_px_pack_input(
    const __half* __restrict__ x, half2_t* __restrict__ packed,
    int B, int K, int T)
{
    const int q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=B*(K/2)*T) return;
    const int t=q%T, row=q/T, pair=row%(K/2), batch=row/(K/2);
    const size_t index=(static_cast<size_t>(batch)*K+2*pair)*T+t;
    packed[q]=make_h2(x[index],x[index+T]);
}

// Eight packed channel pairs from consecutive time positions. Vector paths
// read only aligned, fully in-bounds int4s; the scalar fallback handles tails,
// odd row lengths and padding exactly. There is no 16-bit channel interleave.
__device__ __forceinline__ void v7_px_load8(
    const half2_t* row,int t,int T,int4& lo,int4& hi)
{
    if(t>=0&&t+7<T&&((reinterpret_cast<uintptr_t>(row+t)&15)==0)) {
        lo=*reinterpret_cast<const int4*>(row+t);
        hi=*reinterpret_cast<const int4*>(row+t+4);
    } else {
        const int aligned=t&~3;
        if(t>=0&&aligned+11<T&&((reinterpret_cast<uintptr_t>(row+aligned)&15)==0)) {
            const int4 a=*reinterpret_cast<const int4*>(row+aligned);
            const int4 b=*reinterpret_cast<const int4*>(row+aligned+4);
            const int4 c=*reinterpret_cast<const int4*>(row+aligned+8);
            const int off=t&3;
            if(off==1) {
                lo=make_int4(a.y,a.z,a.w,b.x); hi=make_int4(b.y,b.z,b.w,c.x);
            } else if(off==2) {
                lo=make_int4(a.z,a.w,b.x,b.y); hi=make_int4(b.z,b.w,c.x,c.y);
            } else if(off==3) {
                lo=make_int4(a.w,b.x,b.y,b.z); hi=make_int4(b.w,c.x,c.y,c.z);
            } else {
                lo=a;hi=b;
            }
        } else {
            half2_t* l=reinterpret_cast<half2_t*>(&lo);
            half2_t* h=reinterpret_cast<half2_t*>(&hi);
            #pragma unroll
            for(int i=0;i<4;++i) {
                l[i]=t+i>=0&&t+i<T?row[t+i]:zero_h2();
                h[i]=t+4+i>=0&&t+4+i<T?row[t+4+i]:zero_h2();
            }
        }
    }
}

template<int BM,bool DX,bool BIAS>
__launch_bounds__(256)
__global__ void v7_c1d_packedx_kernel(
    const half2_t* __restrict__ x,const half2_t* __restrict__ w,
    const __half* __restrict__ bias,__half* __restrict__ y,
    int M,int K,int T,int R,int D,int P)
{
    constexpr int BN=128,BK=32,K2=16,AM=BM/16;
    constexpr int AV=K2*BM/(256*4);
    const int tid=threadIdx.x,ty=tid>>4,tx=tid&15;
    const int bm=blockIdx.x*BM,bt=blockIdx.y*BN,batch=blockIdx.z;
    const half2_t* xb=x+static_cast<size_t>(batch)*(K/2)*T;
    alignas(16) __shared__ half2_t As[2][K2][BM+4];
    alignas(16) __shared__ half2_t Bs[2][K2][BN+4];
    int4 pa[AV],pb0,pb1;
    float acc[AM][8];
    #pragma unroll
    for(int i=0;i<AM;++i)
        #pragma unroll
        for(int j=0;j<8;++j) acc[i][j]=0;

    auto load=[&](int r,int kb) {
        #pragma unroll
        for(int u=0;u<AV;++u) {
            const int q=tid*4+u*1024,lm=q%BM,pair=q/BM;
            const size_t index=(static_cast<size_t>(r)*(K/2)+kb*K2+pair)*M+bm+lm;
            pa[u]=bm+lm+3<M?*reinterpret_cast<const int4*>(w+index):make_int4(0,0,0,0);
        }
        const int pair=kb*K2+(tid>>4);
        const int shift=DX?P-r*D:r*D-P;
        const int t=bt+tx*8+shift;
        v7_px_load8(xb+static_cast<size_t>(pair)*T,t,T,pb0,pb1);
    };
    auto put=[&](int buf) {
        #pragma unroll
        for(int u=0;u<AV;++u) {
            const int q=tid*4+u*1024;
            *reinterpret_cast<int4*>(&As[buf][q/BM][q%BM])=pa[u];
        }
        *reinterpret_cast<int4*>(&Bs[buf][tid>>4][tx*8])=pb0;
        *reinterpret_cast<int4*>(&Bs[buf][tid>>4][tx*8+4])=pb1;
    };

    const int blocks=K/BK,steps=R*blocks;
    load(0,0);put(0);__syncthreads();
    int tap=0,kb=0,buf=0;
    for(int step=0;step<steps;++step) {
        if(++kb==blocks) {kb=0;++tap;}
        if(step+1<steps) load(tap,kb);
        __builtin_amdgcn_sched_barrier(0);
        #pragma nounroll
        for(int k=0;k<K2;++k) {
            const int4 av0=*reinterpret_cast<const int4*>(&As[buf][k][ty*4]);
            const int4 bv0=*reinterpret_cast<const int4*>(&Bs[buf][k][tx*4]);
            const int4 bv1=*reinterpret_cast<const int4*>(&Bs[buf][k][tx*4+64]);
            const half2_t* a0=reinterpret_cast<const half2_t*>(&av0);
            const half2_t* b0=reinterpret_cast<const half2_t*>(&bv0);
            const half2_t* b1=reinterpret_cast<const half2_t*>(&bv1);
            half2_t a[AM];
            #pragma unroll
            for(int i=0;i<4;++i) a[i]=a0[i];
            if constexpr(BM==128) {
                const int4 av1=*reinterpret_cast<const int4*>(&As[buf][k][ty*4+64]);
                const half2_t* a1=reinterpret_cast<const half2_t*>(&av1);
                #pragma unroll
                for(int i=0;i<4;++i) a[i+4]=a1[i];
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for(int i=0;i<AM;++i)
                #pragma unroll
                for(int j=0;j<4;++j) {
                    acc[i][j]=fdot2_f16(a[i],b0[j],acc[i][j]);
                    acc[i][j+4]=fdot2_f16(a[i],b1[j],acc[i][j+4]);
                }
            __builtin_amdgcn_sched_barrier(0);
        }
        if(step+1<steps) {put(buf^1);__syncthreads();buf^=1;}
    }
    #pragma unroll
    for(int i=0;i<AM;++i) {
        const int m=bm+ty*4+(i&3)+(i/4)*64;
        if(m>=M) continue;
        const float bv=BIAS?__half2float(bias[m]):0;
        #pragma unroll
        for(int j=0;j<8;++j) {
            const int t=bt+tx*4+(j&3)+(j/4)*64;
            if(t<T) {
                // The targeted production bgemm path first writes an FP16
                // convolution result, then adds FP16 bias in its transpose.
                const float conv=BIAS?__half2float(__float2half(acc[i][j])):acc[i][j];
                y[(static_cast<size_t>(batch)*M+m)*T+t]=__float2half(conv+bv);
            }
        }
    }
}

extern "C" int v7_c1d_packedx_launch(
    const __half* x,const __half* w,const __half* bias,__half* y,
    void* wpack,void* xpack,
    int B,int CI,int CO,int T,int R,int D,int P,int dx,int variant,hipStream_t stream)
{
    if(!x||!w||!y||!wpack||!xpack||B<=0||CI<=0||CO<=0||T<=0||
       R<=0||D<=0||P<0||2*P!=D*(R-1)) return -1;
    if(CI%32||CO%32||variant<0||variant>1) return -2;
    const int M=dx?CI:CO,K=dx?CO:CI,BM=variant==0?128:64;
    const dim3 grid((M+BM-1)/BM,(T+127)/128,B);
    if(!grid_ok(grid)) return -3;
    half2_t* wp=reinterpret_cast<half2_t*>(wpack);
    half2_t* xp=reinterpret_cast<half2_t*>(xpack);
    if(dx) hipLaunchKernelGGL((v7_px_pack_weights<true>),dim3((R*(K/2)*M+255)/256),dim3(256),0,stream,w,wp,CI,CO,R);
    else hipLaunchKernelGGL((v7_px_pack_weights<false>),dim3((R*(K/2)*M+255)/256),dim3(256),0,stream,w,wp,CI,CO,R);
    hipLaunchKernelGGL(v7_px_pack_input,dim3((B*(K/2)*T+255)/256),dim3(256),0,stream,x,xp,B,K,T);
    #define V7_PX_LAUNCH(MM,XX,BB) hipLaunchKernelGGL((v7_c1d_packedx_kernel<MM,XX,BB>),grid,dim3(256),0,stream,xp,wp,bias,y,M,K,T,R,D,P)
    #define V7_PX_CHOOSE(MM) do {if(dx) {V7_PX_LAUNCH(MM,true,false);} else if(bias) {V7_PX_LAUNCH(MM,false,true);} else {V7_PX_LAUNCH(MM,false,false);}} while(0)
    if(variant==0) V7_PX_CHOOSE(128);
    else V7_PX_CHOOSE(64);
    #undef V7_PX_CHOOSE
    #undef V7_PX_LAUNCH
    return static_cast<int>(hipGetLastError());
}
