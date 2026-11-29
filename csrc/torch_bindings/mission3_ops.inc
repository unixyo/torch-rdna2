// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Include inside stable_ops.cpp's existing anonymous namespace, after helpers.
// Include mission3_api.h at the top of stable_ops.cpp (outside its namespace).

bool m3_nonoverlap(const StableTensor& t) {
    const auto sz=t.sizes(),st=t.strides();
    int order[6],n=0;
    if(t.dim()>6)return false;
    for(int i=0;i<t.dim();++i){if(st[i]<0)return false;if(sz[i]>1)order[n++]=i;}
    for(int i=0;i<n;++i)for(int j=i+1;j<n;++j)if(st[order[j]]<st[order[i]]){int x=order[i];order[i]=order[j];order[j]=x;}
    uint64_t span=1;
    for(int i=0;i<n;++i){
        const int a=order[i];
        if(static_cast<uint64_t>(st[a])<span)return false;
        const uint64_t cnt=static_cast<uint64_t>(sz[a]-1),step=static_cast<uint64_t>(st[a]);
        if(cnt && step>(static_cast<uint64_t>(-1)-span)/cnt)return false;
        span+=cnt*step;
    }
    return true;
}
size_t m3_span(const StableTensor& t,size_t eb) {
    if(t.numel()==0)return 0;
    const auto sz=t.sizes(),st=t.strides();
    size_t span=1;
    for(int i=0;i<t.dim();++i){
        if(st[i]<0)return static_cast<size_t>(-1);
        size_t cnt=static_cast<size_t>(sz[i]-1),step=static_cast<size_t>(st[i]);
        if(cnt&&step>(static_cast<size_t>(-1)-span)/cnt)return static_cast<size_t>(-1);
        span+=cnt*step;
    }
    return span>static_cast<size_t>(-1)/eb?static_cast<size_t>(-1):span*eb;
}
bool m3_overlap(const StableTensor& a,size_t ae,const StableTensor& b,size_t be) {
    const size_t an=m3_span(a,ae),bn=m3_span(b,be);
    if(!an||!bn)return false;
    if(an==static_cast<size_t>(-1)||bn==static_cast<size_t>(-1))return true;
    const uintptr_t ap=reinterpret_cast<uintptr_t>(a.data_ptr()),bp=reinterpret_cast<uintptr_t>(b.data_ptr());
    if(ap<=bp)return bp-ap<an;
    return ap-bp<bn;
}
bool m3_qk_disjoint(const StableTensor& q,const StableTensor& k,size_t eb) {
    if(!m3_overlap(q,eb,k,eb))return true;
    const auto qs=q.sizes(),ks=k.sizes(),a=q.strides(),b=k.strides();
    for(int i=0;i<4;++i)if(qs[i]!=ks[i]||a[i]!=b[i])return false;
    const size_t span=(qs[2]-1)*a[2]+qs[3];
    const uintptr_t qp=reinterpret_cast<uintptr_t>(q.data_ptr()),kp=reinterpret_cast<uintptr_t>(k.data_ptr());
    const size_t distance=qp<kp?kp-qp:qp-kp;
    if(distance%eb)return false;
    const size_t delta=distance/eb;
    return a[3]==1&&a[2]>=qs[3]&&a[1]>=static_cast<int64_t>(span)&&
        a[0]>=qs[1]*a[1]&&delta>=span&&delta+span<=static_cast<size_t>(a[1]);
}
struct M3Shape { int64_t B,Hq,Hk,NQ,NK,D,TQ,TK; bool packed; };

int m3_shape(const StableTensor& q,const StableTensor& k,const StableTensor& v,
    const std::optional<StableTensor>& cq,const std::optional<StableTensor>& ck,
    const std::optional<StableTensor>& status,int64_t mq,int64_t mk,M3Shape& sh) {
    sh.packed=cq.has_value()||ck.has_value();
    if(q.dim()!=(sh.packed?3:4)||k.dim()!=q.dim()||v.dim()!=q.dim())return -11;
    if(!q.is_cuda()||!same_cuda_dev(k,q.get_device_index())||!same_cuda_dev(v,q.get_device_index()))return -10;
    if(mq<0||mk<0||mq>16777215||mk>16777215)return -12;
    const auto a=q.sizes(),b=k.sizes(),c=v.sizes();
    for(int i=0;i<k.dim();++i)if(b[i]!=c[i])return -12;
    sh.Hq=a[1];sh.Hk=b[1];sh.D=a[q.dim()-1];
    if(!valid_i32_pos(sh.Hq,65535)||!valid_i32_pos(sh.Hk,65535)||sh.Hq%sh.Hk||
       b[k.dim()-1]!=sh.D||(sh.D!=64&&sh.D!=128&&sh.D!=256))return -12;
    if(sh.packed) {
        if(!cq.has_value()||!ck.has_value()||!status.has_value()||sh.D==256)return -13;
        for(const StableTensor* x:{&*cq,&*ck,&*status})
            if(!same_cuda_dev(*x,q.get_device_index())||!x->is_contiguous()||tensor_scalar_type(*x)!=ScalarType::Int)return -13;
        if(cq->dim()!=1||ck->dim()!=1||cq->numel()!=ck->numel()||cq->numel()<2||cq->numel()>65536||status->numel()!=1)return -13;
        if(m3_overlap(*status,4,*cq,4)||m3_overlap(*status,4,*ck,4))return -13;
        sh.B=cq->numel()-1;sh.NQ=mq;sh.NK=mk;sh.TQ=a[0];sh.TK=b[0];
        if(sh.TQ<0||sh.TK<0||sh.TQ>16777215||sh.TK>16777215)return -12;
        if(!q.is_contiguous()||!k.is_contiguous()||!v.is_contiguous())return -14;
    } else {
        if(status.has_value())return -13;
        sh.B=a[0];sh.NQ=a[2];sh.NK=b[2];sh.TQ=0;sh.TK=0;
        if(!valid_i32_pos(sh.B,65535)||b[0]!=sh.B||mq!=sh.NQ||mk!=sh.NK||
           !valid_i32_pos(sh.NQ)||!valid_i32_pos(sh.NK))return -12;
    }
    return 0;
}

int64_t op_sdpa_v03_fwd(
    const StableTensor& q,const StableTensor& k,const StableTensor& v,const StableTensor& out,
    const std::optional<StableTensor>& lse,const std::optional<StableTensor>& cq,
    const std::optional<StableTensor>& ck,const std::optional<StableTensor>& status,
    int64_t mq,int64_t mk,int64_t left,int64_t right,bool causal,double scale) {
    M3Shape s;int rc=m3_shape(q,k,v,cq,ck,status,mq,mk,s);if(rc)return rc;
    if(left< -1||right< -1||left>16777215||right>16777215)return -15;
    const int io=scalar_type_to_io_code(tensor_scalar_type(q));
    if(io<0)return -16;
    const size_t eb=io==0?4:2;
    const StableTensor* ts[]={&q,&k,&v,&out};int64_t st[12];
    for(int t=0;t<4;++t){
        const auto& x=*ts[t];
        if(!same_cuda_dev(x,q.get_device_index())||x.dim()!=q.dim()||tensor_scalar_type(x)!=tensor_scalar_type(q))return -16;
        if(x.stride(x.dim()-1)!=1||!m3_nonoverlap(x))return -14;
        const auto xs=x.sizes(),xst=x.strides();
        const bool kv=t==1||t==2;
        if(s.packed) {
            if(!x.is_contiguous()||xs[0]!=(kv?s.TK:s.TQ)||xs[1]!=(kv?s.Hk:s.Hq)||xs[2]!=s.D)return -14;
            st[3*t]=0;st[3*t+1]=xst[1];st[3*t+2]=xst[0];
        } else {
            if(xs[0]!=s.B||xs[1]!=(kv?s.Hk:s.Hq)||xs[2]!=(kv?s.NK:s.NQ)||xs[3]!=s.D)return -14;
            for(int j=0;j<3;++j)st[3*t+j]=xst[j];
        }
    }
    for(const auto* x:{&q,&k,&v})if(m3_overlap(out,eb,*x,eb))return -17;
    const int64_t stats=s.packed?s.Hq*s.TQ:s.B*s.Hq*s.NQ;
    float* lp=nullptr;
    if(lse.has_value()) {
        if(!same_cuda_dev(*lse,q.get_device_index())||!lse->is_contiguous()||tensor_scalar_type(*lse)!=ScalarType::Float||lse->numel()!=stats)return -18;
        lp=static_cast<float*>(lse->data_ptr());
    }
    if(s.packed) {
        for(const auto* x:ts)if(m3_overlap(*status,4,*x,eb))return -13;
        if(m3_overlap(out,eb,*cq,4)||m3_overlap(out,eb,*ck,4))return -13;
        if(lse.has_value()&&(m3_overlap(*status,4,*lse,4)||m3_overlap(*lse,4,*cq,4)||m3_overlap(*lse,4,*ck,4)))return -13;
    }
    if(lse.has_value())for(const auto* x:ts)if(m3_overlap(*lse,4,*x,eb))return -17;
    torch::stable::accelerator::DeviceGuard guard(q.get_device_index());
    return rdna2_sdpa_v03_fwd_launch(q.data_ptr(),st[0],st[1],st[2],k.data_ptr(),st[3],st[4],st[5],
        v.data_ptr(),st[6],st[7],st[8],out.data_ptr(),st[9],st[10],st[11],lp,
        s.B,s.Hq,s.Hk,s.NQ,s.NK,s.D,io,causal?1:0,static_cast<float>(scale),current_hip_stream(q),
        s.packed?static_cast<const int32_t*>(cq->data_ptr()):nullptr,
        s.packed?static_cast<const int32_t*>(ck->data_ptr()):nullptr,
        s.packed?static_cast<int32_t*>(status->data_ptr()):nullptr,s.TQ,s.TK,left,right);
}

int64_t op_fa2_v03_bwd(
    const StableTensor& q,const StableTensor& k,const StableTensor& v,const StableTensor& out,const StableTensor& grad_out,
    const StableTensor& lse,const StableTensor& delta,const StableTensor& dq,const StableTensor& dk,const StableTensor& dv,
    const std::optional<StableTensor>& cq,const std::optional<StableTensor>& ck,const std::optional<StableTensor>& status,
    int64_t mq,int64_t mk,int64_t left,int64_t right,bool causal,int64_t variant,double scale) {
    M3Shape s;int rc=m3_shape(q,k,v,cq,ck,status,mq,mk,s);if(rc)return rc;
    if(s.D==256||variant<0||variant>1||left< -1||right< -1||left>16777215||right>16777215)return -15;
    const StableTensor* ts[8]={&q,&k,&v,&out,&grad_out,&dq,&dk,&dv};int64_t st[24];
    for(int t=0;t<8;++t){
        const auto& x=*ts[t];const bool kv=t==1||t==2||t==6||t==7;
        if(!same_cuda_dev(x,q.get_device_index())||x.dim()!=q.dim()||tensor_scalar_type(x)!=ScalarType::Half)return -16;
        const auto xs=x.sizes(),xst=x.strides();
        if(xst[x.dim()-1]!=1||!m3_nonoverlap(x))return -14;
        if(s.packed) {
            if(!x.is_contiguous()||xs[0]!=(kv?s.TK:s.TQ)||xs[1]!=(kv?s.Hk:s.Hq)||xs[2]!=s.D)return -14;
            st[3*t]=0;st[3*t+1]=xst[1];st[3*t+2]=xst[0];
        } else {
            if(xs[0]!=s.B||xs[1]!=(kv?s.Hk:s.Hq)||xs[2]!=(kv?s.NK:s.NQ)||xs[3]!=s.D)return -14;
            for(int j=0;j<3;++j)st[3*t+j]=xst[j];
        }
    }
    for(int t=5;t<8;++t)for(int r=0;r<t;++r)if(m3_overlap(*ts[t],2,*ts[r],2))return -17;
    const int64_t stats=s.packed?s.Hq*s.TQ:s.B*s.Hq*s.NQ;
    for(const auto* x:{&lse,&delta})
        if(!same_cuda_dev(*x,q.get_device_index())||!x->is_contiguous()||tensor_scalar_type(*x)!=ScalarType::Float||x->numel()!=stats)return -18;
    if(m3_overlap(lse,4,delta,4))return -17;
    for(const auto* x:ts)if(m3_overlap(delta,4,*x,2))return -17;
    for(int t=5;t<8;++t)if(m3_overlap(lse,4,*ts[t],2))return -17;
    if(s.packed) {
        for(const auto* x:ts)if(m3_overlap(*status,4,*x,2))return -13;
        for(int t=5;t<8;++t)if(m3_overlap(*ts[t],2,*cq,4)||m3_overlap(*ts[t],2,*ck,4))return -13;
        if(m3_overlap(*status,4,lse,4)||m3_overlap(*status,4,delta,4)||
           m3_overlap(delta,4,*cq,4)||m3_overlap(delta,4,*ck,4))return -13;
    }
    torch::stable::accelerator::DeviceGuard guard(q.get_device_index());
    return fa2_v03_bwd(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),grad_out.data_ptr(),
        static_cast<const float*>(lse.data_ptr()),static_cast<float*>(delta.data_ptr()),
        dq.data_ptr(),dk.data_ptr(),dv.data_ptr(),st,s.B,s.Hq,s.Hk,s.NQ,s.NK,s.D,causal?1:0,variant,
        static_cast<float>(scale),current_hip_stream(q),
        s.packed?static_cast<const int32_t*>(cq->data_ptr()):nullptr,
        s.packed?static_cast<const int32_t*>(ck->data_ptr()):nullptr,
        s.packed?static_cast<int32_t*>(status->data_ptr()):nullptr,s.TQ,s.TK,left,right);
}

int64_t op_head_rmsnorm_rope(
    const StableTensor& q,const StableTensor& k,const StableTensor& f,
    const StableTensor& qg,const StableTensor& kg,double eps,int64_t rot) {
    if(q.dim()!=4||k.dim()!=4||f.dim()!=6||!q.is_cuda())return -10;
    const auto a=q.sizes(),b=k.sizes(),fs=f.sizes();
    const int64_t B=a[0],S=a[1],Hq=a[2],Hk=b[2],D=a[3];
    if(!valid_i32_pos(B,65535)||!valid_i32_pos(S)||!valid_i32_pos(Hq,65535)||!valid_i32_pos(Hk,65535)||
       b[0]!=B||b[1]!=S||b[3]!=D||(D!=64&&D!=128&&D!=256)||rot<0||rot>D||(rot&1))return -11;
    const int io=scalar_type_to_io_code(tensor_scalar_type(q)),qgd=scalar_type_to_io_code(tensor_scalar_type(qg)),
              kgd=scalar_type_to_io_code(tensor_scalar_type(kg));
    if(io<0||qgd<0||kgd<0||tensor_scalar_type(k)!=tensor_scalar_type(q)||tensor_scalar_type(f)!=ScalarType::Float)return -12;
    for(const auto* x:{&k,&f,&qg,&kg})if(!same_cuda_dev(*x,q.get_device_index()))return -12;
    if(q.stride(3)!=1||k.stride(3)!=1||!m3_nonoverlap(q)||!m3_nonoverlap(k))return -13;
    const size_t eb=io==0?4:2;
    if(!m3_qk_disjoint(q,k,eb))return -14;
    const StableTensor* gs[]={&qg,&kg};int64_t gh[2];
    for(int i=0;i<2;++i){
        const auto& g=*gs[i];const int64_t H=i?Hk:Hq;
        if(g.dim()==1){if(g.size(0)!=D||g.stride(0)!=1)return -15;gh[i]=0;}
        else if(g.dim()==2){if(g.size(0)!=H||g.size(1)!=D||g.stride(1)!=1||g.stride(0)<D)return -15;gh[i]=g.stride(0);}
        else return -15;
        const size_t ge=(i?kgd:qgd)==0?4:2;
        if(m3_overlap(g,ge,q,eb)||m3_overlap(g,ge,k,eb))return -14;
    }
    if((fs[0]!=1&&fs[0]!=B)||(fs[1]!=1&&fs[1]!=S)||
       (fs[2]!=1&&(Hq!=Hk||fs[2]!=Hq))||fs[3]!=rot/2||fs[4]!=2||fs[5]!=2||
       f.stride(4)!=2||f.stride(5)!=1)return -16;
    for(int i=0;i<6;++i)if(f.stride(i)<0)return -16;
    if(m3_overlap(f,4,q,eb)||m3_overlap(f,4,k,eb))return -14;
    int64_t st[12]={q.stride(0),q.stride(1),q.stride(2),k.stride(0),k.stride(1),k.stride(2),
        fs[0]==1?0:f.stride(0),fs[1]==1?0:f.stride(1),fs[2]==1?0:f.stride(2),f.stride(3),gh[0],gh[1]};
    torch::stable::accelerator::DeviceGuard guard(q.get_device_index());
    return rdna2_head_rmsnorm_rope_launch(q.data_ptr(),k.data_ptr(),qg.data_ptr(),kg.data_ptr(),
        static_cast<const float*>(f.data_ptr()),st,B,S,Hq,Hk,D,io,qgd,kgd,rot,static_cast<float>(eps),current_hip_stream(q));
}
