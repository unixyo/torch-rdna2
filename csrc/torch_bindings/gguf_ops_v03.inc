// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
extern "C" int rdna2_q8_1_quant_v03(const void*,int8_t*,void*,int,int,int,void*);
extern "C" int rdna2_gguf_gemm_v03(const int8_t*,const void*,const uint8_t*,void*,const float*,int,int,int,int,int,void*);
int64_t op_q8_1_quant_v03(const StableTensor& x,const StableTensor& q,const StableTensor& ds) {
    if(!x.is_cuda())return -10;
    const int dev=x.get_device_index();
    if(!same_cuda_dev(q,dev)||!same_cuda_dev(ds,dev))return -10;
    if(x.dim()!=2||q.dim()!=2||ds.dim()!=3)return -11;
    if(!x.is_contiguous()||!q.is_contiguous()||!ds.is_contiguous())return -12;
    const auto s=x.sizes(),qs=q.sizes(),ss=ds.sizes();
    const int dt=scalar_type_to_io_code(tensor_scalar_type(x));
    if(dt<0||tensor_scalar_type(q)!=ScalarType::Char||tensor_scalar_type(ds)!=ScalarType::Float)return -14;
    if(!valid_i32_pos(s[0])||!valid_i32_pos(s[1])||s[1]%32)return -13;
    if(qs[0]!=s[0]||qs[1]!=s[1]||ss[0]!=s[0]||ss[1]!=s[1]/32||ss[2]!=2)return -13;
    if(reinterpret_cast<uintptr_t>(ds.data_ptr())%8!=0)return -12;
    const size_t xeb=(dt==0)?4u:2u;
    if(m3_overlap(x,xeb,q,1u)||m3_overlap(x,xeb,ds,4u)||m3_overlap(q,1u,ds,4u))return -15;
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_q8_1_quant_v03(x.data_ptr(),static_cast<int8_t*>(q.data_ptr()),ds.data_ptr(),s[0],s[1],dt,current_hip_stream(x));
}
int64_t op_gguf_gemm_v03(const StableTensor& q,const StableTensor& ds,const StableTensor& w,
    const StableTensor& c,const std::optional<StableTensor>& bias,int64_t qt) {
    if(!q.is_cuda())return -10;
    const int dev=q.get_device_index();
    if(!same_cuda_dev(ds,dev)||!same_cuda_dev(w,dev)||!same_cuda_dev(c,dev))return -10;
    if(q.dim()!=2||ds.dim()!=3||c.dim()!=2)return -11;
    if(!q.is_contiguous()||!ds.is_contiguous()||!w.is_contiguous()||!c.is_contiguous())return -12;
    if(reinterpret_cast<uintptr_t>(q.data_ptr())%16!=0||reinterpret_cast<uintptr_t>(ds.data_ptr())%8!=0)return -12;
    const auto a=q.sizes(),s=ds.sizes(),o=c.sizes();
    const int64_t m=a[0],k=a[1],n=o[1];
    if(!valid_i32_pos(m)||!valid_i32_pos(n)||!valid_i32_pos(k)||k%32||o[0]!=m)return -13;
    if(s[0]!=m||s[1]!=k/32||s[2]!=2)return -13;
    if(qt!=2&&qt!=8&&qt!=12&&qt!=13)return -14;
    const int block=qt==2||qt==8?32:256,bytes=qt==2?18:qt==8?34:qt==12?144:176;
    if(k%block||w.numel()!=n*(k/block)*bytes)return -13;
    const int od=scalar_type_to_io_code(tensor_scalar_type(c));
    if(od<0||tensor_scalar_type(q)!=ScalarType::Char||tensor_scalar_type(ds)!=ScalarType::Float||tensor_scalar_type(w)!=ScalarType::Byte)return -14;
    const size_t ceb=(od==0)?4u:2u;
    if(m3_overlap(c,ceb,q,1u)||m3_overlap(c,ceb,ds,4u)||m3_overlap(c,ceb,w,1u))return -15;
    if(bias.has_value()&&(!same_cuda_dev(*bias,dev)||!bias->is_contiguous()||tensor_scalar_type(*bias)!=ScalarType::Float||bias->dim()!=1||bias->numel()!=n||m3_overlap(*bias,4u,c,ceb)))return -16;
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_gguf_gemm_v03(static_cast<const int8_t*>(q.data_ptr()),ds.data_ptr(),
        static_cast<const uint8_t*>(w.data_ptr()),c.data_ptr(),
        bias.has_value()?static_cast<const float*>(bias->data_ptr()):nullptr,m,n,k,qt,od,current_hip_stream(q));
}
