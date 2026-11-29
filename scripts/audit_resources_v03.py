#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""CPU-only resource/ISA evidence extracted from the actual linked device ELF."""
import argparse, hashlib, json, re, shutil, struct, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
def digest(b): return hashlib.sha256(b).hexdigest()
def bundles(raw):
    magic=b"__CLANG_OFFLOAD_BUNDLE__";base=raw.index(magic);p=base+len(magic)
    count,=struct.unpack_from("<Q",raw,p);p+=8
    for _ in range(count):
        off,size,length=struct.unpack_from("<QQQ",raw,p);p+=24
        target=raw[p:p+length].decode();p+=length
        if target.startswith("hip"):
            blob=raw[base+off:base+off+size]
            assert blob[:4]==b"\x7fELF"
            yield target.rsplit("--",1)[-1],blob
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--tu",nargs="+",required=True)
    ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    manifest=json.loads((ROOT/"results/build_manifest.json").read_text())
    so=(ROOT/manifest["hip"]["so_path"]).read_bytes()
    assert digest(so)==manifest["hip"]["so_sha256"]
    result={"schema":3,"binary_sha256":digest(so),"architectures":manifest["hip"]["arches"],
            "whole_build":{"code_objects":0,"vgpr_spills":0,"sgpr_spills":0,"scratch_records":0,"warnings":0},
            "tus":[],"note":"ISA counts are static, not dynamic instruction counts or measured cache residency."}
    objdump=shutil.which("llvm-objdump-22");readobj=shutil.which("llvm-readobj-22")
    assert objdump and readobj
    for tu in manifest["hip"]["tus"]:
        text=(ROOT/tu["log"]).read_text()
        result["whole_build"]["code_objects"]+=len(re.findall(r"Function Name:",text))
        for field,key in (("VGPRs Spill","vgpr_spills"),("SGPRs Spill","sgpr_spills"),(r"ScratchSize \[bytes/lane\]","scratch_records")):
            result["whole_build"][key]+=sum(int(x)>0 for x in re.findall(field+r":\s*(\d+)",text))
        result["whole_build"]["warnings"]+=len(re.findall(r"\bwarning:",text))
        if tu["tu"] not in a.tu: continue
        entry={"tu":tu["tu"],"log_sha256":digest(text.encode()),"resources":tu,"device_elf":[]}
        for arch,blob in bundles((ROOT/tu["obj"]).read_bytes()):
            assert blob in so
            notes=subprocess.run([readobj,"--notes","-"],input=blob,capture_output=True,check=True).stdout.decode()
            isa=subprocess.run([objdump,"-d","--no-show-raw-insn","-"],input=blob,capture_output=True,check=True).stdout.decode()
            private=[int(x) for x in re.findall(r"\.private_segment_fixed_size:\s*(\d+)",notes)]
            vspill=[int(x) for x in re.findall(r"\.vgpr_spill_count:\s*(\d+)",notes)]
            sspill=[int(x) for x in re.findall(r"\.sgpr_spill_count:\s*(\d+)",notes)]
            assert private and len(private)==len(vspill)==len(sspill)
            assert not any(private+vspill+sspill)
            names=("v_dot4c_i32_i8","v_dot4_i32_i8","v_dot2c_f32_f16","ds_read_b128","ds_bpermute_b32","v_exp_f32")
            counts={name:len(re.findall(r"\b"+name+r"(?:_e32|_e64)?\b",isa)) for name in names}
            counts["nt_stores_glc_slc"]=sum("store" in line and "glc" in line and "slc" in line for line in isa.splitlines())
            counts["streaming_loads_slc"]=sum("load" in line and "slc" in line for line in isa.splitlines())
            attention = []
            chunks = re.split(r"(?m)^[0-9a-f]+ <([^>]+)>:\s*$", isa)
            for i in range(1, len(chunks), 2):
                symbol, body = chunks[i], chunks[i+1]
                if "sage35_kernel" not in symbol and "brick_sparse_attention" not in symbol:
                    continue
                detail = {name:len(re.findall(r"\b"+name+r"(?:_e32|_e64)?\b", body)) for name in names}
                detail["dpp_row_share"] = body.count("row_share:")
                detail["dpp_row_xmask"] = body.count("row_xmask:")
                assert detail["ds_bpermute_b32"] == 0
                assert detail["ds_read_b128"] and detail["dpp_row_share"] and detail["v_exp_f32"]
                attention.append({"symbol":symbol, "isa_counts":detail})
            if tu["tu"] in ("sage_v35.hip", "sparge_brick_v03.hip"):
                assert attention, "main attention symbols were not found"
            entry["device_elf"].append({"arch":arch,"sha256":digest(blob),"kernel_count":len(private),
                "present_in_final_library":True,"zero_private_and_spills":True,"isa_counts":counts,
                "main_attention_kernels":attention})
        assert {x["arch"] for x in entry["device_elf"]}==set(result["architectures"])
        result["tus"].append(entry)
    assert len(result["tus"])==len(a.tu)
    assert result["whole_build"]["code_objects"]==manifest["hip"]["total_kernel_code_objects"]
    assert not any(v for k,v in result["whole_build"].items() if k!="code_objects")
    out=(ROOT/a.out).resolve() if not a.out.is_absolute() else a.out.resolve()
    out.relative_to(ROOT);out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"out":str(out.relative_to(ROOT)),"gate":result["whole_build"],
                      "isa":[{"tu":r["tu"],"counts":r["device_elf"][0]["isa_counts"]} for r in result["tus"]]}))
if __name__=="__main__":main()
