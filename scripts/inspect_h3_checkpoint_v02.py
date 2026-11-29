#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Read-only safetensors header inventory; no tensor loading or GPU initialization."""
from pathlib import Path
import argparse,json,struct
ROOT=Path(__file__).resolve().parents[1]
def inspect(path):
    with path.open("rb") as stream:
        size=struct.unpack("<Q",stream.read(8))[0]
        if size>128*1024*1024: raise ValueError("Unexpected safetensors header size")
        header=json.loads(stream.read(size))
    keys={k:v for k,v in header.items() if k!="__metadata__"}
    selected={k:v for k,v in keys.items() if len(keys)<50 or "transformer_blocks.0." in k or ("decoder" in k.lower() and (".0." in k or ".1." in k))}
    return {"path":str(path),"file_bytes":path.stat().st_size,"header_bytes":size,"metadata":({key:"omitted: saved prompt is not needed for tensor provenance" for key in header.get("__metadata__",{})} if path.suffix==".latent" else header.get("__metadata__",{})),"tensor_count":len(keys),"prefixes":sorted(set(k.split(".")[0] for k in keys)),"selected_tensors":selected}
def main():
    parser=argparse.ArgumentParser();parser.add_argument("paths",nargs="+");parser.add_argument("--output",required=True)
    a=parser.parse_args();rows=[inspect(Path(p)) for p in a.paths]
    (ROOT/a.output).write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps(rows,indent=2))
if __name__=="__main__":main()
