// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Include inside stable_ops.cpp's anonymous namespace after its tensor helpers.
// Register BRICK_V03_SCHEMAS(m) and BRICK_V03_IMPLEMENTATIONS(m) in the
// corresponding TORCH_LIBRARY and TORCH_LIBRARY_IMPL blocks. Host g++ only.

extern "C" int rdna2_brick_prepare_v03(
    const void*,size_t,size_t,size_t,const void*,size_t,size_t,size_t,
    const int32_t*,const int32_t*,int8_t*,int8_t*,float*,float*,float*,float*,float*,
    uint8_t*,uint8_t*,int,int,int,int,int,float,void*);
extern "C" int rdna2_brick_attention_v03(
    const void*,size_t,size_t,size_t,const int32_t*,const int32_t*,const int32_t*,
    const int8_t*,const int8_t*,const float*,const float*,const uint8_t*,const uint8_t*,
    void*,int,int,int,int,int,int,void*);

inline bool brick_tensor(const StableTensor& x,int32_t dev,ScalarType dtype,int64_t count) {
    return same_cuda_dev(x,dev)&&x.is_contiguous()&&tensor_scalar_type(x)==dtype&&x.numel()==count;
}

int64_t op_brick_prepare_v03(
    const StableTensor& q,const StableTensor& k,
    const StableTensor& map,const StableTensor& valid_counts,
    const StableTensor& qq,const StableTensor& kq,const StableTensor& qs_t,const StableTensor& ks_t,
    const StableTensor& mean,const StableTensor& qpool,const StableTensor& kpool,
    const StableTensor& qbad,const StableTensor& kbad,double scale) {
    if(!q.is_cuda()||q.dim()!=4||k.dim()!=4||map.dim()!=1||valid_counts.dim()!=1)return -10;
    const int32_t dev=q.get_device_index();
    if(!same_cuda_dev(k,dev)||!strides_nonneg_4d(q)||!strides_nonneg_4d(k))return -11;
    const int64_t B=q.size(0),H=q.size(1),N=q.size(2),NP=map.numel();
    if(B<=0||H<=0||H>65535||B>65535/H||!valid_i32_pos(N)||
       NP<N||NP>16777215||NP%64||q.size(3)!=128)return -12;
    if(k.size(0)!=B||k.size(1)!=H||k.size(2)!=N||k.size(3)!=128)return -12;
    const auto dtype=tensor_scalar_type(q);
    const int DT=scalar_type_to_io_code(dtype);
    if(DT<0||tensor_scalar_type(k)!=dtype)return -13;
    const int64_t BH=B*H,NB=NP/64;
    if(!brick_tensor(map,dev,ScalarType::Int,NP)||
       !brick_tensor(valid_counts,dev,ScalarType::Int,NB)||
       !brick_tensor(qq,dev,ScalarType::Char,BH*NP*128)||
       !brick_tensor(kq,dev,ScalarType::Char,BH*NP*128)||
       !brick_tensor(qs_t,dev,ScalarType::Float,BH*NB)||
       !brick_tensor(ks_t,dev,ScalarType::Float,BH*NB)||
       !brick_tensor(mean,dev,ScalarType::Float,BH*128)||
       !brick_tensor(qpool,dev,ScalarType::Float,BH*NB*128)||
       !brick_tensor(kpool,dev,ScalarType::Float,BH*NB*128)||
       !brick_tensor(qbad,dev,ScalarType::Byte,BH*NP)||
       !brick_tensor(kbad,dev,ScalarType::Byte,BH*NP))return -14;
    const StableTensor* writable[9]={&qq,&kq,&qs_t,&ks_t,&mean,&qpool,&kpool,&qbad,&kbad};
    for(int i=0;i<9;++i) {
        const void* p=writable[i]->data_ptr();
        if(p==q.data_ptr()||p==k.data_ptr()||p==map.data_ptr()||p==valid_counts.data_ptr())return -15;
        for(int j=0;j<i;++j)if(p==writable[j]->data_ptr())return -15;
    }
    const auto qst=q.strides(),kst=k.strides();
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_brick_prepare_v03(
        q.data_ptr(),qst[0],qst[1],qst[2],k.data_ptr(),kst[0],kst[1],kst[2],
        static_cast<const int32_t*>(map.data_ptr()),static_cast<const int32_t*>(valid_counts.data_ptr()),
        static_cast<int8_t*>(qq.data_ptr()),static_cast<int8_t*>(kq.data_ptr()),
        static_cast<float*>(qs_t.data_ptr()),static_cast<float*>(ks_t.data_ptr()),
        static_cast<float*>(mean.data_ptr()),static_cast<float*>(qpool.data_ptr()),static_cast<float*>(kpool.data_ptr()),
        static_cast<uint8_t*>(qbad.data_ptr()),static_cast<uint8_t*>(kbad.data_ptr()),
        B,H,N,NP,DT,static_cast<float>(scale),current_hip_stream(q));
}

int64_t op_brick_attention_v03(
    const StableTensor& v,const StableTensor& map,
    const StableTensor& lut,const StableTensor& counts,
    const StableTensor& qq,const StableTensor& kq,const StableTensor& qs_t,const StableTensor& ks_t,
    const StableTensor& qbad,const StableTensor& kbad,const StableTensor& out) {
    if(!v.is_cuda()||v.dim()!=4||out.dim()!=4||map.dim()!=1||lut.dim()!=2||counts.dim()!=1)return -10;
    const int32_t dev=v.get_device_index();
    if(!strides_nonneg_4d(v))return -11;
    const int64_t B=v.size(0),H=v.size(1),N=v.size(2),NP=map.numel();
    if(B<=0||H<=0||H>65535||B>65535/H||!valid_i32_pos(N)||
       NP<N||NP>16777215||NP%64||v.size(3)!=128)return -12;
    const int64_t BH=B*H,NB=NP/64,capacity=lut.size(1);
    if(lut.size(0)!=BH*NB||capacity<=0||capacity>NB)return -12;
    const auto dtype=tensor_scalar_type(v);
    const int DT=scalar_type_to_io_code(dtype);
    if(DT<0||!brick_tensor(out,dev,dtype,BH*N*128))return -13;
    if(out.size(0)!=B||out.size(1)!=H||out.size(2)!=N||out.size(3)!=128)return -13;
    if(!brick_tensor(map,dev,ScalarType::Int,NP)||
       !brick_tensor(lut,dev,ScalarType::Int,BH*NB*capacity)||
       !brick_tensor(counts,dev,ScalarType::Int,BH*NB)||
       !brick_tensor(qq,dev,ScalarType::Char,BH*NP*128)||
       !brick_tensor(kq,dev,ScalarType::Char,BH*NP*128)||
       !brick_tensor(qs_t,dev,ScalarType::Float,BH*NB)||
       !brick_tensor(ks_t,dev,ScalarType::Float,BH*NB)||
       !brick_tensor(qbad,dev,ScalarType::Byte,BH*NP)||
       !brick_tensor(kbad,dev,ScalarType::Byte,BH*NP))return -14;
    const StableTensor* inputs[10]={&v,&map,&lut,&counts,&qq,&kq,&qs_t,&ks_t,&qbad,&kbad};
    for(int i=0;i<10;++i)if(out.data_ptr()==inputs[i]->data_ptr())return -15;
    const auto st=v.strides();
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_brick_attention_v03(
        v.data_ptr(),st[0],st[1],st[2],static_cast<const int32_t*>(map.data_ptr()),
        static_cast<const int32_t*>(lut.data_ptr()),static_cast<const int32_t*>(counts.data_ptr()),
        static_cast<const int8_t*>(qq.data_ptr()),static_cast<const int8_t*>(kq.data_ptr()),
        static_cast<const float*>(qs_t.data_ptr()),static_cast<const float*>(ks_t.data_ptr()),
        static_cast<const uint8_t*>(qbad.data_ptr()),static_cast<const uint8_t*>(kbad.data_ptr()),
        out.data_ptr(),B,H,N,NP,capacity,DT,current_hip_stream(v));
}

#define BRICK_V03_SCHEMAS(m) \
    m.def("brick_prepare_v03(Tensor q, Tensor k, Tensor index_map, Tensor valid_counts, Tensor(a!) qq, Tensor(b!) kq, Tensor(c!) qs, Tensor(d!) ks, Tensor(e!) mean, Tensor(f!) qpool, Tensor(g!) kpool, Tensor(h!) qbad, Tensor(i!) kbad, float scale) -> int"); \
    m.def("brick_attention_v03(Tensor v, Tensor index_map, Tensor lut, Tensor counts, Tensor qq, Tensor kq, Tensor qs, Tensor ks, Tensor qbad, Tensor kbad, Tensor(a!) out) -> int");
#define BRICK_V03_IMPLEMENTATIONS(m) \
    m.impl("brick_prepare_v03",TORCH_BOX(&op_brick_prepare_v03)); \
    m.impl("brick_attention_v03",TORCH_BOX(&op_brick_attention_v03));
