// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
//
// Pure C-ABI runtime profile implementation with lazy dlopen HSA CU topology.
#include "../common/rdna2_runtime.h"

#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>

namespace {

// Minimal HSA ABI definitions (avoids <hsa/hsa.h> header or link dependency).
using hsa_status_t = uint32_t;
struct hsa_agent_t { uint64_t handle; };
constexpr hsa_status_t kHsaSuccess = 0;
constexpr uint32_t kHsaAgentInfoDevice = 17;
constexpr uint32_t kHsaDeviceTypeGpu = 1;
constexpr uint32_t kHsaAmdAgentInfoComputeUnitCount = 0xA002u;
constexpr uint32_t kHsaAmdAgentInfoBdfid = 0xA006u;
constexpr uint32_t kHsaAmdAgentInfoDomain = 0xA00Fu;
constexpr uint32_t kHsaAmdAgentInfoCoopCuCount = 0xA014u;

using hsa_agent_get_info_fn = hsa_status_t (*)(hsa_agent_t, uint32_t, void*);
using hsa_iterate_agents_cb = hsa_status_t (*)(hsa_agent_t, void*);
using hsa_iterate_agents_fn = hsa_status_t (*)(hsa_iterate_agents_cb, void*);

struct HsaProbeState {
    hsa_agent_get_info_fn get_info = nullptr;
    uint32_t domain = 0;
    uint32_t bdf = 0;
    int physical_cu = 0;
    int cooperative_cu = 0;
};

hsa_status_t hsa_agent_cb(hsa_agent_t agent, void* data) {
    auto* st = static_cast<HsaProbeState*>(data);
    uint32_t dev_type = 0;
    if (st->get_info(agent, kHsaAgentInfoDevice, &dev_type) != kHsaSuccess ||
        dev_type != kHsaDeviceTypeGpu) {
        return kHsaSuccess;
    }
    uint32_t domain = 0, bdf = 0;
    if (st->get_info(agent, kHsaAmdAgentInfoBdfid, &bdf) != kHsaSuccess ||
        st->get_info(agent, kHsaAmdAgentInfoDomain, &domain) != kHsaSuccess ||
        domain != st->domain || bdf != st->bdf) {
        return kHsaSuccess;
    }
    uint32_t phys = 0, coop = 0;
    if (st->get_info(agent, kHsaAmdAgentInfoComputeUnitCount, &phys) == kHsaSuccess) {
        st->physical_cu = static_cast<int>(phys);
    }
    if (st->get_info(agent, kHsaAmdAgentInfoCoopCuCount, &coop) == kHsaSuccess) {
        st->cooperative_cu = static_cast<int>(coop);
    }
    return kHsaSuccess;
}

bool query_hsa_cu_topology(uint32_t domain, uint32_t bdf, int* phys_cu, int* coop_cu) {
    void* handle = dlopen("libhsa-runtime64.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!handle) {
        handle = dlopen("libhsa-runtime64.so.1", RTLD_LAZY | RTLD_LOCAL);
    }
    if (!handle) return false;
    auto iter_fn = reinterpret_cast<hsa_iterate_agents_fn>(dlsym(handle, "hsa_iterate_agents"));
    auto info_fn = reinterpret_cast<hsa_agent_get_info_fn>(dlsym(handle, "hsa_agent_get_info"));
    if (!iter_fn || !info_fn) return false;

    HsaProbeState st;
    st.get_info = info_fn;
    st.domain = domain;
    st.bdf = bdf;
    if (iter_fn(hsa_agent_cb, &st) != kHsaSuccess) return false;
    if (st.physical_cu <= 0) return false;
    *phys_cu = st.physical_cu;
    *coop_cu = st.cooperative_cu;
    return true;
}

} // namespace

extern "C" int rdna2_runtime_get_profile(int device_index, rdna2_device_profile_t* out) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    out->device_index = device_index;
    out->cu_per_multiprocessor = 1;

    int rt_ver = 0;
    if (hipRuntimeGetVersion(&rt_ver) == hipSuccess) {
        out->hip_runtime_version = rt_ver;
    }

    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, device_index) != hipSuccess) {
        return -2;
    }
    std::string arch(p.gcnArchName);
    auto colon = arch.find(':');
    if (colon != std::string::npos) arch.resize(colon);
    std::snprintf(out->arch, sizeof(out->arch), "%s", arch.c_str());

    out->reported_multiprocessors = p.multiProcessorCount;
    out->shared_mem_per_block = p.sharedMemPerBlock;
    out->shared_mem_per_multiprocessor = p.sharedMemPerMultiprocessor;
    out->total_global_bytes = p.totalGlobalMem;
    out->is_rdna2 = (arch == "gfx1030" || arch == "gfx1031" || arch == "gfx1032") ? 1 : 0;

    char pci[32]{};
    unsigned domain = 0, bus = 0, slot = 0, func = 0;
    if (out->is_rdna2 &&
        hipDeviceGetPCIBusId(pci, sizeof(pci), device_index) == hipSuccess &&
        std::sscanf(pci, "%x:%x:%x.%x", &domain, &bus, &slot, &func) == 4) {
        int phys = 0, coop = 0;
        const uint32_t bdf = (bus << 8) | (slot << 3) | func;
        if (query_hsa_cu_topology(domain, bdf, &phys, &coop)) {
            out->physical_compute_units = phys;
            out->cooperative_compute_units = coop;
            int reported_phys_mp = 0;
            if (hipDeviceGetAttribute(&reported_phys_mp,
                                      hipDeviceAttributePhysicalMultiProcessorCount,
                                      device_index) == hipSuccess &&
                reported_phys_mp > 0 &&
                (phys == reported_phys_mp || phys == 2 * reported_phys_mp)) {
                out->cu_per_multiprocessor = phys / reported_phys_mp;
                out->cu_count_verified = 1;
            }
        }
    }

    const int eff_cu = out->reported_multiprocessors * out->cu_per_multiprocessor;
    const bool hw_flagship = (out->cu_count_verified != 0) &&
                             (arch == "gfx1030") &&
                             (eff_cu == 80) &&
                             (out->physical_compute_units == 80) &&
                             (out->total_global_bytes >= (uint64_t(15) << 30)) &&
                             (out->total_global_bytes <= (uint64_t(17) << 30));
    const char* req = std::getenv("TORCH_RDNA2_TIER");
    const bool force_univ = (req && std::strcmp(req, "universal") == 0);
    out->is_flagship_80cu = (hw_flagship && !force_univ) ? 1 : 0;
    return 0;
}
