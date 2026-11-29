#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""CPU verification and raw frame extraction for the completed H3 MP4."""
import argparse,hashlib,json,os
from pathlib import Path
for name in ("CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES"):
    os.environ[name]=""
import av,numpy as np
from PIL import Image
from v02_bench_common import target_path,save_json
ap=argparse.ArgumentParser()
ap.add_argument("--video",required=True)
ap.add_argument("--out",required=True)
a=ap.parse_args()
path=target_path(a.video);out=target_path(a.out);out.mkdir(parents=True,exist_ok=True)
container=av.open(str(path));stream=container.streams.video[0]
row={"video":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
     "codec":stream.codec_context.name,"declared_frames":stream.frames,
     "width":stream.width,"height":stream.height,
     "average_rate":str(stream.average_rate),"fps":float(stream.average_rate),
     "duration_s":None if stream.duration is None else float(stream.duration*stream.time_base),
     "raw_frames":[],"adjacent_frame_mean_absolute_difference":[]}
last=None;count=0;means=[]
for i,frame in enumerate(container.decode(stream)):
    image=frame.to_ndarray(format="rgb24")
    assert image.shape==(640,640,3),image.shape
    means.append(float(image.mean()))
    if last is not None:row["adjacent_frame_mean_absolute_difference"].append(float(np.abs(image.astype(np.int16)-last.astype(np.int16)).mean()))
    if i in (0,62,123):
        dest=out/("frame_"+str(i).zfill(3)+".png");Image.fromarray(image).save(dest)
        row["raw_frames"].append({"index":i,"path":str(dest),"rgb_sha256":hashlib.sha256(image.tobytes()).hexdigest(),
                                 "min":int(image.min()),"max":int(image.max()),"std":float(image.std())})
    last=image;count=i+1
container.close()
row["decoded_frames"]=count
row["frame_mean_range"]=[min(means),max(means)]
row["passed"]=count==124 and row["width"]==640 and row["height"]==640 and row["fps"]==24
save_json(out/"inspection.json",row)
print(json.dumps({k:v for k,v in row.items() if k!="adjacent_frame_mean_absolute_difference"}),flush=True)
assert row["passed"],"H3 output dimensions/frame count/fps differ from the requested workflow"
