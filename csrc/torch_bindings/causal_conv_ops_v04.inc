// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Included inside stable_ops.cpp's anonymous namespace.
inline void conv04_require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
inline void conv04_layout(const StableTensor& t, int32_t dev, bool channel_dense = true) {
    conv04_require(same_cuda_dev(t, dev) && tensor_scalar_type(t) == ScalarType::Half,
                   "fp16_conv3d: tensors must be FP16 on the same CUDA/HIP device");
    conv04_require(t.dim() == 5, "fp16_conv3d: expected rank-five tensor");
    const auto sz = t.sizes(), st = t.strides();
    conv04_require(!channel_dense || st[1] == 1, "fp16_conv3d: channel stride must be one");
    for (int i = 0; i < 5; ++i) {
        conv04_require(valid_i32_pos(sz[i], 1048576) && st[i] >= 0,
                       "fp16_conv3d: invalid shape or stride");
    }
}
StableTensor op_fp16_conv3d_v04(
    const StableTensor& x, const StableTensor& weight,
    const std::optional<StableTensor>& bias,
    const std::optional<StableTensor>& residual,
    const std::optional<StableTensor>& cache,
    torch::headeronly::IntHeaderOnlyArrayRef stride,
    torch::headeronly::IntHeaderOnlyArrayRef padding,
    int64_t pad_zero_t,
    const std::optional<StableTensor>& packed_weight,
    bool upsample2x,
    int64_t residual_mode
) {
    conv04_require(x.is_cuda(), "fp16_conv3d: CUDA/HIP input required");
    const int32_t dev = x.get_device_index();
    conv04_layout(x, dev); conv04_layout(weight, dev, !packed_weight.has_value());
    conv04_require(stride.size() == 3 && padding.size() == 3,
                   "fp16_conv3d: stride and padding must have three entries");
    conv04_require(pad_zero_t >= 0 && pad_zero_t <= 1048576,
                   "fp16_conv3d: invalid temporal zero prefix");
    for (int i = 0; i < 3; ++i) {
        conv04_require(valid_i32_pos(stride[i], 65535) && padding[i] >= 0 && padding[i] <= 1048576,
                       "fp16_conv3d: invalid stride or padding");
    }
    const auto xs = x.sizes(), ws = weight.sizes();
    const auto xt = x.strides(), wt = weight.strides();
    conv04_require(xs[1] == ws[1], "fp16_conv3d: input/filter channel mismatch");
    rdna2_conv3d_v04_params p{};
    p.n = xs[0]; p.ci = xs[1]; p.co = ws[0];
    p.id = xs[2]; p.ih = xs[3]; p.iw = xs[4];
    p.kt = ws[2]; p.kh = ws[3]; p.kw = ws[4];
    p.sd = stride[0]; p.sh = stride[1]; p.sw = stride[2];
    p.pd = padding[0]; p.ph = padding[1]; p.pw = padding[2];
    p.pad_zero_t = pad_zero_t;
    p.upsample2x = upsample2x ? 1 : 0;
    conv04_require(residual_mode >= 0 && residual_mode <= 4 &&
                   (residual_mode == 0 || residual.has_value()),
                   "fp16_conv3d: invalid private residual mode or missing residual");
    p.residual_mode = static_cast<int>(residual_mode);
    conv04_require(!upsample2x || (p.id == 1 && p.kt == 1 && p.sd == 1 &&
                   p.pd == 0 && p.pad_zero_t == 0 && !cache.has_value()),
                   "fp16_conv3d: implicit nearest2x requires one-frame Conv2d without a temporal cache");
    p.xs_n = xt[0]; p.xs_t = xt[2]; p.xs_h = xt[3]; p.xs_w = xt[4];
    p.ws_o = wt[0]; p.ws_t = wt[2]; p.ws_h = wt[3]; p.ws_w = wt[4];
    const void* wp = weight.data_ptr();
    if (packed_weight.has_value()) {
        const auto& packed = *packed_weight;
        conv04_require(p.ci % 8 == 0 && same_cuda_dev(packed, dev) &&
                       tensor_scalar_type(packed) == ScalarType::Half &&
                       packed.dim() == 6 && packed.is_contiguous(),
                       "fp16_conv3d: packed filter must be contiguous FP16 CK8 on the input device");
        const int64_t expected[6] = {p.kt, p.kh, p.kw, p.ci/8, p.co, 8};
        for (int i=0; i<6; ++i)
            conv04_require(packed.size(i) == expected[i],
                           "fp16_conv3d: packed filter must have shape [kT,kH,kW,CI/8,CO,8]");
        wp = packed.data_ptr();
        conv04_require((reinterpret_cast<uintptr_t>(wp) & 15u) == 0,
                       "fp16_conv3d: packed filter requires 16-byte alignment");
        p.packed_weight = 1;
    }
    const void* cp = nullptr;
    if (cache.has_value()) {
        conv04_layout(*cache, dev);
        const auto cs = cache->sizes(), ct = cache->strides();
        conv04_require(cs[0] == xs[0] && cs[1] == xs[1] && cs[3] == xs[3] && cs[4] == xs[4],
                       "fp16_conv3d: cache geometry mismatch");
        p.cache_t = cs[2];
        p.cs_n = ct[0]; p.cs_t = ct[2]; p.cs_h = ct[3]; p.cs_w = ct[4];
        cp = cache->data_ptr();
    }
    const int64_t numer[3] = {
        int64_t(p.id) + p.pad_zero_t + p.cache_t + 2LL*p.pd - p.kt,
        int64_t(p.ih) * (upsample2x ? 2 : 1) + 2LL*p.ph - p.kh,
        int64_t(p.iw) * (upsample2x ? 2 : 1) + 2LL*p.pw - p.kw
    };
    for (int i = 0; i < 3; ++i)
        conv04_require(numer[i] >= 0, "fp16_conv3d: kernel exceeds padded input");
    const int64_t os[5] = {p.n, p.co, numer[0]/p.sd + 1, numer[1]/p.sh + 1, numer[2]/p.sw + 1};
    int64_t count = 1;
    for (int i = 0; i < 5; ++i) {
        conv04_require(valid_i32_pos(os[i], 1048576) && count <= 2147483647LL / os[i],
                       "fp16_conv3d: output exceeds supported indexing range");
        count *= os[i];
    }
    conv04_require(int64_t(p.ci)*p.kt*p.kh*p.kw <= 2147483647LL,
                   "fp16_conv3d: filter reduction exceeds supported indexing range");
    p.od = os[2]; p.oh = os[3]; p.ow = os[4];
    conv04_require(residual_mode < 2 || (p.id == 1 && p.kt == 1 && p.od == 1 &&
                   p.sd == 1 && p.pd == 0 && p.pad_zero_t == 0 && p.cache_t == 0 &&
                   p.oh % 2 == 0 && p.ow % 2 == 0),
                   "fp16_conv3d: mapped residual requires one-frame output with even spatial dimensions");
    const int64_t ost[5] = {os[2]*os[3]*os[4]*os[1], 1, os[3]*os[4]*os[1], os[4]*os[1], os[1]};
    const void *bp = nullptr, *rp = nullptr;
    if (bias.has_value()) {
        conv04_require(same_cuda_dev(*bias, dev) && tensor_scalar_type(*bias) == ScalarType::Half &&
                       bias->dim() == 1 && bias->size(0) == p.co && bias->is_contiguous(),
                       "fp16_conv3d: bias must be contiguous FP16 [out_channels]");
        bp = bias->data_ptr();
    }
    if (residual.has_value()) {
        conv04_layout(*residual, dev);
        const auto rs = residual->sizes(), rt = residual->strides();
        int64_t expected[5] = {os[0], os[1], os[2], os[3], os[4]};
        if (residual_mode >= 2) {
            expected[1] *= residual_mode >= 3 ? 2 : 1;
            expected[3] /= 2;
            expected[4] /= 2;
        }
        const int64_t expected_stride[5] = {
            expected[2]*expected[3]*expected[4]*expected[1], 1,
            expected[3]*expected[4]*expected[1], expected[4]*expected[1], expected[1]};
        for (int i = 0; i < 5; ++i)
            conv04_require(rs[i] == expected[i] && (rs[i] == 1 || rt[i] == expected_stride[i]),
                           "fp16_conv3d: residual must be packed NDHWC with the selected mode's shape");
        rp = residual->data_ptr();
    }
    torch::stable::accelerator::DeviceGuard guard(dev);
    int32_t dt = 0, device_type = 0;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_dtype(x.get(), &dt));
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_device_type(x.get(), &device_type));
    AtenTensorHandle out_handle = nullptr;
    TORCH_ERROR_CODE_CHECK(aoti_torch_empty_strided(5, os, ost, dt, device_type, dev, &out_handle));
    StableTensor out(out_handle);
    const int rc = rdna2_fp16_conv3d_v04(x.data_ptr(), wp, bp, rp, cp, out.data_ptr(),
                                         &p, current_hip_stream(x));
    if (rc != 0)
        throw std::runtime_error("fp16_conv3d: HIP launch failed, code " + std::to_string(rc));
    return out;
}


StableTensor op_causal_vae_norm_v04(
    const StableTensor& x, const StableTensor& gamma,
    const std::optional<StableTensor>& bias, double scale, bool silu
) {
    conv04_require(x.is_cuda() && tensor_scalar_type(x)==ScalarType::Half &&
                   (x.dim()==4 || x.dim()==5), "causal_vae_norm: FP16 NHWC/NDHWC input required");
    const int32_t dev=x.get_device_index();
    const auto sz=x.sizes(), st=x.strides();
    const int ndim=x.dim(), channels=sz[1];
    conv04_require(channels==64 || channels==96 || channels==128 || channels==144 ||
                   channels==192 || channels==256 || channels==288 || channels==384 ||
                   channels==512 || channels==576 || channels==1152,
                   "causal_vae_norm: unsupported channel count");
    int64_t os[5]={}, ost[5]={};
    int64_t count=1;
    for(int i=0;i<ndim;++i) {
        conv04_require(sz[i]>0 && count<=2147483647LL/sz[i],
                       "causal_vae_norm: input exceeds supported indexing range");
        count*=sz[i]; os[i]=sz[i];
    }
    ost[1]=1;
    int64_t current=channels;
    for(int i=ndim-1;i>=2;--i) {ost[i]=current;current*=sz[i];}
    ost[0]=current;
    for(int i=0;i<ndim;++i)
        conv04_require(sz[i]==1 || st[i]==ost[i], "causal_vae_norm: packed channels-last input required");
    conv04_require(std::isfinite(scale) && std::isfinite(static_cast<float>(scale)),
                   "causal_vae_norm: finite FP32 scale required");
    conv04_require(same_cuda_dev(gamma,dev) && tensor_scalar_type(gamma)==ScalarType::Half &&
                   gamma.is_contiguous() && gamma.numel()==channels,
                   "causal_vae_norm: packed FP16 gamma with C elements required");
    const void* bp=nullptr;
    if(bias.has_value()) {
        conv04_require(same_cuda_dev(*bias,dev) && tensor_scalar_type(*bias)==ScalarType::Half &&
                       bias->is_contiguous() && bias->numel()==channels,
                       "causal_vae_norm: packed FP16 bias with C elements required");
        bp=bias->data_ptr();
    }
    conv04_require((reinterpret_cast<uintptr_t>(x.data_ptr())%4)==0 &&
                   (reinterpret_cast<uintptr_t>(gamma.data_ptr())%4)==0 &&
                   (!bp || (reinterpret_cast<uintptr_t>(bp)%4)==0),
                   "causal_vae_norm: half2-aligned pointers required");
    torch::stable::accelerator::DeviceGuard guard(dev);
    int32_t dt=0,device_type=0;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_dtype(x.get(),&dt));
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_device_type(x.get(),&device_type));
    AtenTensorHandle handle=nullptr;
    TORCH_ERROR_CODE_CHECK(aoti_torch_empty_strided(ndim,os,ost,dt,device_type,dev,&handle));
    StableTensor out(handle);
    const int rc=rdna2_causal_vae_norm_v04(x.data_ptr(),gamma.data_ptr(),bp,out.data_ptr(),
                        count/channels,channels,static_cast<float>(scale),silu?1:0,current_hip_stream(x));
    if(rc!=0) throw std::runtime_error("causal_vae_norm: HIP launch failed, code "+std::to_string(rc));
    return out;
}
