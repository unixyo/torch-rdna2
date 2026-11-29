// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
extern "C" int rdna2_sage_v35_strided_launch(const void*,size_t,size_t,size_t,const void*,const void*,int8_t*,int8_t*,float*,float*,float*,void*,size_t,size_t,size_t,int,int,int,int,int,int,int,float,void*);

int64_t op_sdpa_sage_v35(
    const StableTensor& q, const StableTensor& k_hnd, const StableTensor& v_hnd,
    const StableTensor& qq, const StableTensor& kq, const StableTensor& qs_t, const StableTensor& ks_t,
    const StableTensor& kmean, const StableTensor& out,
    bool causal, double scale
) {
    if (!q.is_cuda() || q.dim() != 4) return -10;
    const int32_t dev = q.get_device_index();
    const StableTensor* all[8] = {&k_hnd, &v_hnd, &qq, &kq, &qs_t, &ks_t, &kmean, &out};
    for (int i = 0; i < 8; ++i) if (!same_cuda_dev(*all[i], dev)) return -10;
    if (k_hnd.dim() != 4 || v_hnd.dim() != 4 || out.dim() != 4 ||
        !k_hnd.is_contiguous() || !v_hnd.is_contiguous() ||
        !qq.is_contiguous() || !kq.is_contiguous() || !qs_t.is_contiguous() || !ks_t.is_contiguous() || !kmean.is_contiguous()) return -11;
    if (!strides_nonneg_4d(q) || !strides_nonneg_4d(out) || !m3_nonoverlap(out)) return -12;
    const auto qs = q.sizes(), ks = k_hnd.sizes(), vs = v_hnd.sizes(), os = out.sizes();
    const int64_t B = qs[0], H = qs[1], NQ = qs[2], NK = ks[2], D = qs[3], BH = B * H;
    if (!valid_i32_pos(B, 65535) || !valid_i32_pos(H, 65535) || !valid_i32_pos(BH, 65535) ||
        !valid_i32_pos(NQ) || !valid_i32_pos(NK) || D != 128) return -12;
    if (ks[0] != B || ks[1] != H || ks[3] != D || vs[0] != B || vs[1] != H || vs[2] != NK || vs[3] != D ||
        os[0] != B || os[1] != H || os[2] != NQ || os[3] != D) return -13;
    const ScalarType st = tensor_scalar_type(q);
    if (tensor_scalar_type(out) != st || tensor_scalar_type(k_hnd) != ScalarType::Half || tensor_scalar_type(v_hnd) != ScalarType::Half) return -14;
    if (tensor_scalar_type(qq) != ScalarType::Char || tensor_scalar_type(kq) != ScalarType::Char ||
        tensor_scalar_type(qs_t) != ScalarType::Float || tensor_scalar_type(ks_t) != ScalarType::Float ||
        tensor_scalar_type(kmean) != ScalarType::Float) return -14;
    if (qq.numel() < BH * NQ * D || kq.numel() < BH * NK * D ||
        qs_t.numel() < BH * ((NQ + 127) / 128) * 2 || ks_t.numel() < BH * ((NK + 63) / 64) || kmean.numel() < BH * D) return -15;
    const auto qst = q.strides(), ost = out.strides();
    const int io_dtype = scalar_type_to_io_code(st);
    if (io_dtype < 0) return -15;
    const size_t io_eb = (io_dtype == 0) ? 4u : 2u;
    const StableTensor* wr[6] = {&out, &qq, &kq, &qs_t, &ks_t, &kmean};
    const size_t wr_eb[6] = {io_eb, 1u, 1u, 4u, 4u, 4u};
    const StableTensor* rd[3] = {&q, &k_hnd, &v_hnd};
    const size_t rd_eb[3] = {io_eb, 2u, 2u};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (m3_overlap(*wr[i], wr_eb[i], *rd[j], rd_eb[j])) return -16;
        }
        for (int j = i + 1; j < 6; ++j) {
            if (m3_overlap(*wr[i], wr_eb[i], *wr[j], wr_eb[j])) return -16;
        }
    }
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(q);
    return static_cast<int64_t>(rdna2_sage_v35_strided_launch(
        q.data_ptr(), qst[0], qst[1], qst[2],
        k_hnd.data_ptr(), v_hnd.data_ptr(),
        static_cast<int8_t*>(qq.data_ptr()), static_cast<int8_t*>(kq.data_ptr()),
        static_cast<float*>(qs_t.data_ptr()), static_cast<float*>(ks_t.data_ptr()),
        static_cast<float*>(kmean.data_ptr()),
        out.data_ptr(), ost[0], ost[1], ost[2],
        static_cast<int>(B), static_cast<int>(H), static_cast<int>(NQ),
        static_cast<int>(NK), static_cast<int>(D),
        io_dtype, causal ? 1 : 0, static_cast<float>(scale), stream
    ));
}

