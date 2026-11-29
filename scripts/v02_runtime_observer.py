# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Runtime-only descriptor and token-order observation. Never reads dependency source."""
from __future__ import annotations
import copy,functools,hashlib,inspect,math,weakref
import torch
from torch.utils._python_dispatch import TorchDispatchMode,_get_current_dispatch_mode

def wrap_descriptor(owner,name,around):
    descriptor=inspect.getattr_static(owner,name)
    kind="classmethod" if isinstance(descriptor,classmethod) else "staticmethod" if isinstance(descriptor,staticmethod) else "method"
    raw=descriptor.__func__ if kind!="method" else descriptor
    @functools.wraps(raw)
    def wrapped(*args,**kwargs):
        return around(raw,args,kwargs)
    setattr(owner,name,classmethod(wrapped) if kind=="classmethod" else staticmethod(wrapped) if kind=="staticmethod" else wrapped)
    return {"owner":owner.__module__+"."+owner.__name__,"name":name,"descriptor":kind,
            "signature":str(inspect.signature(raw))}

def tensor_args(value,prefix=""):
    if isinstance(value,torch.Tensor):
        yield prefix,value
    elif isinstance(value,dict):
        for k,v in value.items():
            if str(k) not in ("model_options","patches","patches_replace"):
                yield from tensor_args(v,prefix+"."+str(k))
    elif isinstance(value,(tuple,list)):
        for i,v in enumerate(value):yield from tensor_args(v,prefix+"."+str(i))
    elif type(value).__name__=="NodeOutput":
        values=getattr(value,"result",None)
        if isinstance(values,(tuple,list,dict)):yield from tensor_args(values,prefix+".result")
    elif "nested" in type(value).__name__.lower():
        # Runtime object metadata only; never inspect implementation source.
        for name in ("tensors","_tensors","nested_tensors","tensor_list"):
            values=getattr(value,name,None)
            if isinstance(values,(tuple,list,dict)):
                yield from tensor_args(values,prefix+"."+name)
                break

def bind_call(raw,args,kwargs):
    try:return inspect.signature(raw).bind_partial(*args,**kwargs)
    except (TypeError,ValueError):return None

class VideoTokenTracker(TorchDispatchMode):
    """Fail-closed symbolic order tracing through actual Torch tensor operations.

    Verified BCTHW roots come from actual sampler component boundaries or a
    linked public unpack call. Exact reshape and permutation operations establish
    patch-token order. Named model inputs alone are unverified. Sequence
    permutations/indexing are not silently accepted. Unknown operations drop metadata.
    """
    def __init__(self,state):
        super().__init__()
        self.state=state;self.records={};self.observations=[];self.counter=0
        self.active=False;self.root_observations=[];self.unsupported={};self.observer_errors=[];self.root_serial=0;self.mode_owner=None;self.recording=True;self.scatter_indices=[];self.scatter_destinations=set();self.row_views={}
    def event(self,kind,**values):
        self.counter+=1
        row={"event":self.counter,"kind":kind,"forward_ordinal":self.state.get("forward_ordinal"),
             "layer_index":self.state.get("layer_index"),**values}
        if len(self.observations)<5000:self.observations.append(row)
        return row
    def get(self,t):
        if not isinstance(t,torch.Tensor):return None
        found=self.records.get(id(t))
        return found[1] if found and found[0]() is t else None
    def put(self,t,metadata):
        if isinstance(t,torch.Tensor):
            try:storage=(str(t.device),t.untyped_storage().data_ptr())
            except Exception:storage=None
            self.records[id(t)]=(weakref.ref(t),metadata,storage)
    def invalidate_storage(self,t):
        try:storage=(str(t.device),t.untyped_storage().data_ptr())
        except Exception:
            self.records.clear();return
        for key,value in list(self.records.items()):
            if value[0]() is None or value[2]==storage:self.records.pop(key,None)
    def begin_packed_boundary(self,tensor,path,components):
        if _get_current_dispatch_mode() is not None:
            self.observer_errors.append({"operator":"begin_packed_boundary","error":"pre-existing dispatch mode","type":"UnverifiedModeStack"})
            return False
        self.root_serial+=1
        # This seed proves only the actual packed predictor input identity.
        # It deliberately contains no inferred video shape or axes.
        meta={"packed_source":True,"packed_shape":list(tensor.shape),"components":copy.deepcopy(components),
              "origin":{"boundary":self.root_serial,"argument":path,"forward_ordinal":None},
              "chain":[self.event("sampler_packed_predictor_input",path=path,shape=list(tensor.shape),
                                  dtype=str(tensor.dtype),components=components)]}
        self.records={key:value for key,value in self.records.items() if value[0]() is not None}
        self.put(tensor,meta)
        self.active=True;self.mode_owner="guider";self.__enter__()
        return True
    def observe_public_unpack(self,combined,latent_shapes,result):
        """Link observed public unpack output; never infer a component from total length."""
        meta=self.get(combined)
        shapes=[list(map(int,shape)) for shape in latent_shapes]
        outputs=list(result) if isinstance(result,(tuple,list)) else []
        event=self.event("public_unpack_latents",input_shape=list(combined.shape),
                         actual_latent_shapes=shapes,output_shapes=[list(t.shape) for t in outputs if isinstance(t,torch.Tensor)],
                         linked_packed_input=bool(meta and meta.get("packed_source")))
        if not self.active or not self.recording or meta is None or not meta.get("packed_source"):
            return {"verified":False,"reason":"unpack input has no packed predictor lineage","event":event}
        expected=[component["shape"] for component in meta["components"]]
        if shapes!=expected or len(outputs)!=len(shapes) or not all(isinstance(t,torch.Tensor) and list(t.shape)==shape for t,shape in zip(outputs,shapes)):
            return {"verified":False,"reason":"actual unpack shapes/order differ from actual sampler components","event":event}
        if list(combined.shape)!=meta["packed_shape"] or combined.ndim!=3 or combined.shape[1]!=1:
            return {"verified":False,"reason":"packed predictor shape was changed","event":event}
        if not shapes or any(not shape or shape[0]!=combined.shape[0] for shape in shapes):
            return {"verified":False,"reason":"inconsistent unpack batch dimensions","event":event}
        if sum(math.prod(shape[1:]) for shape in shapes)!=combined.shape[-1]:
            return {"verified":False,"reason":"unpack components do not cover the complete packed input","event":event}
        candidates=[i for i,shape in enumerate(shapes) if len(shape)==5]
        if len(candidates)!=1:
            return {"verified":False,"reason":"sampler has no unique observed 5D video component","event":event}
        index=candidates[0];video=outputs[index]
        # Public CPU sentinel proof confirms a contiguous per-batch component
        # layout. Runtime storage, offset and strides must match that same view.
        expected_offset=combined.storage_offset()+sum(math.prod(shape[1:]) for shape in shapes[:index])
        expected_strides=[int(combined.shape[-1])]
        for dim in range(1,len(shapes[index])):expected_strides.append(math.prod(shapes[index][dim+1:]))
        same_storage=video.untyped_storage().data_ptr()==combined.untyped_storage().data_ptr()
        if video.dtype!=combined.dtype or video.device!=combined.device or not combined.is_contiguous() or not same_storage or video.storage_offset()!=expected_offset or any(size>1 and stride!=expected for size,stride,expected in zip(video.shape,video.stride(),expected_strides)):
            return {"verified":False,"reason":"public unpack runtime view differs from tested ordered component contract","event":event}
        event.update({"component_index":index,"component_offset":int(expected_offset),"component_stride":list(video.stride()),
                      "same_storage":True,"verified":True})
        axes=[[{"base":label,"extent":int(size),"part":"whole"}] for label,size in
              zip(("batch","channel","time","height","width"),video.shape)]
        path=meta["components"][index].get("path","unpack."+str(index))
        self.put(video,{"axes":axes,"origin":copy.deepcopy(meta["origin"]),"root_argument":path,
                        "conv_corroborated":False,"video_source_verified":True,
                        "chain":(copy.deepcopy(meta["chain"])+[event])[-24:]})
        return {"verified":True,"component_index":index,"event":event}
    def begin_video_boundary(self,tensor,path,evidence):
        if _get_current_dispatch_mode() is not None:
            self.observer_errors.append({"operator":"begin_video_boundary","error":"pre-existing dispatch mode","type":"UnverifiedModeStack"})
            return
        self.root_serial+=1
        axes=[[{"base":label,"extent":int(size),"part":"whole"}] for label,size in
              zip(("batch","channel","time","height","width"),tensor.shape)]
        origin={"boundary":self.root_serial,"argument":path,"forward_ordinal":None}
        self.put(tensor,{"axes":axes,"origin":origin,"root_argument":path,"conv_corroborated":False,
                        "video_source_verified":True,
                        "chain":[self.event("sampler_noisy_video_component",path=path,shape=list(tensor.shape),evidence=evidence)]})
        self.active=True;self.mode_owner="guider";self.__enter__()
    def end_video_boundary(self):
        if self.active and self.mode_owner=="guider":
            self.__exit__(None,None,None);self.active=False;self.mode_owner=None
    def root_pre(self,module,args,kwargs):
        bound=bind_call(module.forward,args,kwargs)
        arguments=dict(bound.arguments) if bound is not None else {"args":args,"kwargs":kwargs}
        self.observations=[]
        self.records={key:value for key,value in self.records.items() if value[0]() is not None}
        if self.active:
            for path,tensor in tensor_args(arguments):
                prior=self.get(tensor)
                if prior is not None and prior.get("video_source_verified",False):
                    meta=copy.deepcopy(prior);meta["origin"]["forward_ordinal"]=self.state.get("forward_ordinal")
                    meta["chain"].append(self.event("linked_model_argument",argument=path,shape=list(tensor.shape)))
                    self.put(tensor,meta)
        observations=[];candidates=[]
        for name,tensor in tensor_args(arguments):
            try:shape=list(tensor.shape)
            except RuntimeError:
                observations.append({"argument":name,"tensor_type":type(tensor).__name__,"shape":"not directly representable"})
                continue
            if tensor.ndim in (3,4,5):
                observation={"argument":name,"shape":shape,"dtype":str(tensor.dtype)}
                observations.append(observation)
                key=name.lstrip(".").split(".")[0]
                if tensor.ndim==5 and key in ("x","hidden_states","sample","video","video_latents","latents"):
                    candidates.append((name,tensor,observation))
        if len(candidates)==1:
            name,tensor,observation=candidates[0]
            labels=("batch","channel","time","height","width")
            axes=[[{"base":label,"extent":int(size),"part":"whole"}] for label,size in zip(labels,tensor.shape)]
            previous=self.get(tensor) if self.active else None
            if previous is not None:
                meta=copy.deepcopy(previous)
                meta["origin"]["forward_ordinal"]=self.state.get("forward_ordinal")
                meta["chain"].append(self.event("linked_model_video_input",**observation))
                self.put(tensor,meta)
            elif not self.active:
                self.root_serial+=1
                self.put(tensor,{"axes":axes,"root_argument":name.lstrip("."),"conv_corroborated":False,
                    "origin":{"boundary":self.root_serial,"argument":name,"forward_ordinal":self.state.get("forward_ordinal")},
                    "video_source_verified":False,
                    "chain":[self.event("unlinked_model_video_input",**observation)]})
        argument_types={name:{"type":type(value).__module__+"."+type(value).__name__,
                              "nested_container_attributes":[attr for attr in ("tensors","_tensors","nested_tensors","tensor_list")
                                  if isinstance(getattr(value,attr,None),(tuple,list,dict))]}
                        for name,value in arguments.items() if not isinstance(value,(str,int,float,bool))}
        self.root_observations.append({"forward_ordinal":self.state.get("forward_ordinal"),
                                       "signature":str(inspect.signature(module.forward)),"input_components":observations,
                                       "argument_types":argument_types,"video_candidate_count":len(candidates)})
        if not self.active:
            if _get_current_dispatch_mode() is not None:
                self.observer_errors.append({"operator":"root_pre","error":"pre-existing dispatch mode","type":"UnverifiedModeStack"})
                return
            self.active=True;self.mode_owner="root";self.__enter__()
    def root_post(self):
        if self.active and self.mode_owner=="root":
            self.__exit__(None,None,None);self.active=False;self.mode_owner=None
    @staticmethod
    def reshape_axes(axes,new_shape):
        pending=[copy.deepcopy(atom) for group in axes for atom in group]
        groups=[]
        for size in map(int,new_shape):
            if size<=0:return None
            group=[];remaining=size
            if remaining==1:
                if pending and pending[0]["extent"]==1:group.append(pending.pop(0))
                else:group.append({"base":"unit","extent":1,"part":"whole"})
            else:
                while remaining>1:
                    if not pending:return None
                    atom=pending.pop(0);extent=atom["extent"]
                    if extent==1:group.append(atom);continue
                    if remaining%extent==0:
                        group.append(atom);remaining//=extent
                    elif extent%remaining==0:
                        outer={**atom,"extent":remaining,"part":"outer"}
                        inner={**atom,"extent":extent//remaining,"part":"inner"}
                        group.append(outer);pending.insert(0,inner);remaining=1
                    else:return None
            groups.append(group)
        if any(atom["extent"]!=1 for atom in pending):return None
        return groups
    def attach(self,out,meta,event):
        m=copy.deepcopy(meta)
        m["chain"]=(m.get("chain",[])+[event])[-24:]
        self.put(out,m)
        if "axes" in m and out.ndim in (2,3) and m.get("video_source_verified",False):
            token_axis=out.ndim-2
            atoms=[atom for atom in m["axes"][token_axis] if atom["base"]!="unit" and not(atom["extent"]==1 and atom["base"] in ("batch","channel"))]
            if [atom["base"] for atom in atoms]==["time","height","width"] and all(atom["part"]!="inner" for atom in atoms):
                grid=[atom["extent"] for atom in atoms]
                if math.prod(grid)==out.shape[token_axis]:
                    token={"axis":token_axis,"grid":grid,"video_offset":0,"video_tokens":math.prod(grid),
                           "global_suffix":0,"sequence":int(out.shape[token_axis]),"chain":m["chain"],
                           "grid_chain":m["chain"],"root_argument":m["root_argument"],"origin":m["origin"],
                           "video_source_verified":m.get("video_source_verified",False)}
                    self.put(out,token)
    @staticmethod
    def known_equal(a,b):
        return all(a.get(k)==b.get(k) for k in ("axis","grid","video_offset","video_tokens","global_suffix","sequence","origin"))
    def attention_output(self,q,result):
        if not self.recording:return
        meta=self.get(q)
        if meta and "axis" in meta and result.shape==q.shape:
            self.attach(result,meta,self.event("attention_preserves_query_positions",shape=list(result.shape)))
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs={} if kwargs is None else kwargs
        before=[]
        if self.active and self.recording:
            before=[{"path":path,"shape":list(t.shape),
                     "metadata":{key:value for key,value in self.get(t).items() if key in ("axis","axes","grid","sequence","origin","packed_source","video_source_verified")}}
                    for path,t in tensor_args((args,kwargs)) if self.get(t) is not None]
        result=func(*args,**kwargs)
        try:
            if self.active and self.recording:self.observe_row_view(func,args,kwargs,result)
            value=self.observe_result(func,args,kwargs,result)
            outputs=[t for _,t in tensor_args(result)]
            if before and outputs and not any(self.get(t) is not None for t in outputs):
                self.event("lineage_dropped",op=str(func),schema=str(func._schema),known_inputs=before,
                           output_shapes=[list(t.shape) for t in outputs],
                           scalar_arguments=[{"index":i,"value":arg} for i,arg in enumerate(args)
                                             if arg is None or isinstance(arg,(int,float,bool,str))])
            return value
        except Exception as exc:
            self.observer_errors.append({"operator":str(func),"error":str(exc),"type":type(exc).__name__})
            return result
    def observe_row_view(self,func,args,kwargs,result):
        if str(func)!="aten.slice.Tensor" or not args or not isinstance(args[0],torch.Tensor) or not isinstance(result,torch.Tensor):return
        parent=args[0]
        if parent.ndim!=2 or result.ndim!=2 or not parent.is_contiguous() or not result.is_contiguous():return
        dim=int(args[1] if len(args)>1 else kwargs.get("dim",0))%2
        if dim!=0:return
        start=args[2] if len(args)>2 else kwargs.get("start")
        stop=args[3] if len(args)>3 else kwargs.get("end")
        step=args[4] if len(args)>4 else kwargs.get("step",1)
        start,stop,step=slice(start,stop,step).indices(int(parent.shape[0]))
        if step!=1 or stop<=start or tuple(result.shape)!=(stop-start,parent.shape[1]):return
        same=parent.untyped_storage().data_ptr()==result.untyped_storage().data_ptr()
        if not same or result.storage_offset()!=parent.storage_offset()+start*parent.shape[1]:return
        evidence={"parent_shape":list(parent.shape),"view_shape":list(result.shape),"start":start,"stop":stop,"step":step,
                  "parent_stride":list(parent.stride()),"view_stride":list(result.stride()),
                  "parent_storage_offset":int(parent.storage_offset()),"view_storage_offset":int(result.storage_offset())}
        self.row_views[id(result)]=(weakref.ref(result),weakref.ref(parent),evidence)
    def copy_view_context(self,destination):
        row=self.row_views.get(id(destination))
        if row is None or row[0]() is not destination:return None
        parent=row[1]()
        if parent is None or not parent.is_contiguous() or not destination.is_contiguous():return None
        evidence=row[2]
        if list(parent.shape)!=evidence["parent_shape"] or list(destination.shape)!=evidence["view_shape"]:return None
        if parent.untyped_storage().data_ptr()!=destination.untyped_storage().data_ptr():return None
        if destination.storage_offset()!=parent.storage_offset()+evidence["start"]*parent.shape[1]:return None
        return parent,copy.deepcopy(self.get(parent)),copy.deepcopy(evidence)
    def bridge_copy_to_parent(self,destination,source,source_meta,context):
        if context is None or source.shape!=destination.shape:return
        parent,parent_meta,evidence=context
        begin,end=evidence["start"],evidence["stop"]
        if parent_meta is not None and parent_meta.get("axis")==0:
            first=parent_meta["video_offset"];last=first+parent_meta["video_tokens"]
            if end<=first or begin>=last:
                self.attach(parent,parent_meta,self.event("view_copy_global_rows_preserves_video",**evidence))
                return
        if source_meta is None or source_meta.get("axis")!=0 or source_meta["sequence"]!=source.shape[0]:return
        # Cross-storage source values are observed before the destination write;
        # a same-storage source alias remains outside this proof.
        if source.untyped_storage().data_ptr()==destination.untyped_storage().data_ptr():return
        projected=copy.deepcopy(source_meta)
        projected["video_offset"]+=begin;projected["sequence"]=int(parent.shape[0])
        projected["global_suffix"]=projected["sequence"]-projected["video_offset"]-projected["video_tokens"]
        if projected["global_suffix"]<0:return
        if parent_meta is not None and not self.known_equal(parent_meta,projected):return
        event=self.event("copy_into_observed_row_view",**evidence,video_offset=projected["video_offset"],global_suffix=projected["global_suffix"])
        self.attach(parent,projected,event)
        self.get(parent)["token_origin_chain"]=copy.deepcopy(self.get(parent)["chain"])
    def restore_pointwise_parent(self,destination,context,inplace_meta,op):
        if context is None:return
        parent,parent_meta,evidence=context
        if parent_meta is None or parent_meta.get("axis")!=0:return
        first=parent_meta["video_offset"];last=first+parent_meta["video_tokens"]
        begin,end=evidence["start"],evidence["stop"]
        if end<=first or begin>=last:
            self.attach(parent,parent_meta,self.event("global_view_inplace_preserves_video",op=op,**evidence))
            return
        if inplace_meta is not None and inplace_meta.get("axis")==0:
            projected=copy.deepcopy(inplace_meta)
            projected["video_offset"]+=begin;projected["sequence"]=int(parent.shape[0])
            projected["global_suffix"]=projected["sequence"]-projected["video_offset"]-projected["video_tokens"]
            if self.known_equal(projected,parent_meta):
                self.attach(parent,parent_meta,self.event("video_view_pointwise_preserves_order",op=op,**evidence))
    def observe_scatter_indices(self,args,kwargs):
        if len(args)<3 or not isinstance(args[0],torch.Tensor):return None
        destination,indices,values=args[:3]
        if not isinstance(indices,(tuple,list)) or len(indices)!=1 or not isinstance(indices[0],torch.Tensor):return None
        index=indices[0]
        if index.ndim!=1 or index.dtype not in (torch.bool,torch.int64) or index.numel()>1000000:return None
        key=(str(destination.device),destination.untyped_storage().data_ptr())
        if not (self.get(values) is not None or self.get(destination) is not None or key in self.scatter_destinations):return None
        self.scatter_destinations.add(key)
        cpu=index.detach().cpu().contiguous().clone()
        positions=cpu.nonzero(as_tuple=False).flatten().tolist() if cpu.dtype==torch.bool else cpu.tolist()
        positions=[int(i)+destination.shape[0] if int(i)<0 else int(i) for i in positions]
        runs=[]
        for i in positions:
            if runs and runs[-1][1]==i:runs[-1][1]=i+1
            else:runs.append([i,i+1])
        digest=hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()
        record={"destination_stride":list(destination.stride()),"destination_is_contiguous":destination.is_contiguous(),
                "index_dtype":str(cpu.dtype),"index_shape":list(cpu.shape),"index_sha256":digest,
                "selected_count":len(positions),"selected_runs":runs,
                "injective":len(set(positions))==len(positions),"in_range":all(0<=i<destination.shape[0] for i in positions),
                "accumulate":bool(args[3] if len(args)>3 else kwargs.get("accumulate",False)),
                "destination_shape":list(destination.shape),"values_shape":list(values.shape)}
        if len(self.scatter_indices)<32:self.scatter_indices.append({"tensor":cpu,"metadata":record})
        self.event("actual_index_put_rows",**record)
        return record

    def bridge_row_scatter(self,args,result,record,source_meta,destination_meta):
        destination,indices,values=args[:3]
        # The observed H3 scatter writes whole rows through one boolean mask.
        # No broadcast, repeated indices, accumulation, or row permutation.
        if (not isinstance(result,torch.Tensor) or destination.ndim!=2 or values.ndim!=2 or not destination.is_contiguous() or
            result.shape!=destination.shape or values.shape[1]!=destination.shape[1] or
            record["index_dtype"]!="torch.bool" or record["index_shape"]!=[destination.shape[0]] or
            record["selected_count"]!=values.shape[0] or not record["selected_count"] or
            not record["in_range"] or not record["injective"] or record["accumulate"]):
            return
        runs=record["selected_runs"]
        if destination_meta is not None and destination_meta.get("axis")==0:
            first=destination_meta["video_offset"];last=first+destination_meta["video_tokens"]
            if all(end<=first or start>=last for start,end in runs):
                self.attach(result,destination_meta,self.event("global_rows_write_preserves_video",**record))
            return
        if (source_meta is None or source_meta.get("axis")!=0 or
            source_meta["sequence"]!=values.shape[0] or len(runs)!=1 or
            runs[0][1]-runs[0][0]!=values.shape[0] or
            destination.untyped_storage().data_ptr()==values.untyped_storage().data_ptr()):
            return
        meta=copy.deepcopy(source_meta)
        meta["video_offset"]+=runs[0][0]
        meta["sequence"]=int(destination.shape[0])
        meta["global_suffix"]=meta["sequence"]-meta["video_offset"]-meta["video_tokens"]
        if meta["global_suffix"]<0:return
        event=self.event("contiguous_video_rows_insertion",**record,video_offset=meta["video_offset"],global_suffix=meta["global_suffix"])
        self.attach(result,meta,event)
        self.get(result)["token_origin_chain"]=copy.deepcopy(self.get(result)["chain"])
    def observe_result(self,func,args,kwargs,result):
        if not self.active or not self.recording:return result
        name=str(func)
        if name=="comfy_kitchen.rms_rope_split_half_.default":
            proof=self.state.get("rms_rope_public_contract",{})
            if proof.get("schema")==str(func._schema):
                from v02_rms_rope_public_bridge import bridge_rms_rope_metadata
                if bridge_rms_rope_metadata(self,args,kwargs):return result
        if getattr(func._schema,"is_mutable",False):
            scatter_record=self.observe_scatter_indices(args,kwargs) if name=="aten.index_put_.default" else None
            scatter_source=copy.deepcopy(self.get(args[2])) if scatter_record is not None else None
            scatter_destination=copy.deepcopy(self.get(args[0])) if scatter_record is not None else None
            values=list(tensor_args((args,kwargs)))
            known_inputs=[{"path":path,"shape":list(t.shape),
                           "metadata":{key:value for key,value in self.get(t).items() if key in ("axis","axes","grid","sequence","origin","video_source_verified")}}
                          for path,t in values if self.get(t) is not None]
            if known_inputs:
                self.event("mutable_operation_observed",op=name,schema=str(func._schema),known_inputs=known_inputs,
                           all_tensor_inputs=[{"path":path,"shape":list(t.shape)} for path,t in values],
                           output_shapes=[list(t.shape) for _,t in tensor_args(result)],
                           scalar_arguments=[{"index":i,"value":value} for i,value in enumerate(args)
                                             if value is None or isinstance(value,(int,float,bool,str))])
            written=[]
            for index,argument in enumerate(func._schema.arguments):
                if argument.alias_info is not None and argument.alias_info.is_write:
                    value=args[index] if index<len(args) else kwargs.get(argument.name)
                    written.extend(t for _,t in tensor_args(value))
            pointwise_inplace=name.startswith(("aten.mul_.","aten.add_.","aten.sub_.","aten.div_.","aten.addcmul_."))
            inplace_meta=copy.deepcopy(self.get(args[0])) if pointwise_inplace and args else None
            if inplace_meta is not None:
                for _,tensor in values:
                    other=self.get(tensor)
                    if other is not None and "axis" in other and "axis" in inplace_meta and not self.known_equal(inplace_meta,other):
                        inplace_meta=None;break
            row_contexts=[(tensor,self.copy_view_context(tensor)) for tensor in written] if pointwise_inplace or name.startswith("aten.copy_.") else []
            source=self.get(args[1]) if name.startswith("aten.copy_.") and len(args)>1 else None
            source=copy.deepcopy(source) if source is not None else None
            copy_context=self.copy_view_context(args[0]) if name.startswith("aten.copy_.") and len(args)>1 else None
            for tensor in written:self.invalidate_storage(tensor)
            if scatter_record is not None:
                self.bridge_row_scatter(args,result,scatter_record,scatter_source,scatter_destination)
            if source is not None and isinstance(result,torch.Tensor) and result.is_contiguous() and result.shape==args[1].shape:
                self.attach(result,source,self.event("copy_from_verified_source",op=name))
            if copy_context is not None:self.bridge_copy_to_parent(args[0],args[1],source,copy_context)
            if pointwise_inplace and inplace_meta is not None and isinstance(result,torch.Tensor) and result.is_contiguous():
                self.attach(result,inplace_meta,self.event("inplace_pointwise_preserves_positions",op=name,shape=list(result.shape)))
            for tensor,context in row_contexts:
                self.restore_pointwise_parent(tensor,context,inplace_meta if pointwise_inplace else None,name)
            return result
        ins=[(t,self.get(t)) for _,t in tensor_args((args,kwargs))]
        known=[(t,m) for t,m in ins if m is not None]
        outputs=[t for _,t in tensor_args(result)]
        if not known:return result
        x,m=known[0]
        def apply(out,meta,kind,**extra):
            self.attach(out,meta,self.event(kind,op=name,input_shape=list(x.shape),output_shape=list(out.shape),**extra))
        if m.get("packed_source"):
            if name.startswith("aten.cat.") and isinstance(result,torch.Tensor) and isinstance(args[0],(tuple,list)) and len(args[0])==1 and args[0][0] is x and result.shape==x.shape:
                apply(result,m,"packed_single_input_concat_identity")
                return result
            packed_safe=("aten.mul.","aten.div.","aten.add.","aten.sub.","aten.neg.",
                         "aten.clone.","aten.detach.","aten._to_copy.","aten.to.dtype","aten.to.device","aten.alias.","aten.contiguous.")
            # Packed input has not yet established any spatial axes. Only known
            # pointwise/copy/cast transformations may reach the public unpack.
            compatible=all(z is None and t.numel()==1 or z is not None and z.get("packed_source") and z.get("origin")==m["origin"] for t,z in ins)
            if name.startswith(packed_safe) and compatible:
                for output in outputs:
                    if output.shape==x.shape:apply(output,m,"packed_positionwise")
            else:
                self.event("unhandled_packed_operation",op=name,input_shape=list(x.shape),
                           input_shapes=[list(t.shape) for t,_ in ins],
                           scalar_arguments=[{"index":i,"value":value} for i,value in enumerate(args)
                                             if value is None or isinstance(value,(int,float,bool,str))],
                           output_shapes=[list(t.shape) for t in outputs])
            return result
        if name=="aten.pad.default" and isinstance(result,torch.Tensor) and len(args)>1:
            pads=args[1]
            if isinstance(pads,(tuple,list)) and all(isinstance(z,int) and z==0 for z in pads) and result.shape==x.shape:
                apply(result,m,"identity_zero_padding",padding=list(pads),mode=args[2] if len(args)>2 else kwargs.get("mode"))
                return result
        # Conv3d gives a specified B,C,T,H,W result. Only named video roots can seed it.
        if name.startswith(("aten.convolution","aten.conv3d.")) and isinstance(result,torch.Tensor) and x.ndim==result.ndim==5 and "axes" in m:
            if [g[0]["base"] if len(g)==1 else None for g in m["axes"]]==["batch","channel","time","height","width"]:
                mm=copy.deepcopy(m)
                mm["axes"]=[[{"base":label,"extent":int(size),"part":"whole"}] for label,size in zip(("batch","channel","time","height","width"),result.shape)]
                mm["conv_corroborated"]=True
                apply(result,mm,"conv3d_video_grid",grid=list(result.shape[-3:]),weight_shape=list(args[1].shape))
            return result
        if name=="aten.einsum.default" and isinstance(result,torch.Tensor) and len(args)>1:
            equation=args[0];operands=args[1]
            if isinstance(equation,str) and isinstance(operands,(tuple,list)) and len(operands)==1 and operands[0] is x and equation.count("->")==1:
                lhs,rhs=equation.replace(" ","").split("->")
                # A single input, unique labels, and a complete output bijection
                # rule out reductions, diagonals, ellipses and broadcasting.
                if lhs.isalpha() and lhs.isascii() and rhs.isalpha() and rhs.isascii() and len(lhs)==len(set(lhs))==len(rhs)==x.ndim and set(lhs)==set(rhs) and len(set(rhs))==len(rhs):
                    perm=[lhs.index(label) for label in rhs]
                    if list(result.shape)==[int(x.shape[i]) for i in perm] and ("axes" in m or "axis" in m):
                        mm=copy.deepcopy(m)
                        if "axes" in mm:mm["axes"]=[mm["axes"][i] for i in perm]
                        if "axis" in mm:mm["axis"]=perm.index(mm["axis"])
                        apply(result,mm,"single_input_bijective_einsum",equation=equation,permutation=perm)
                        return result
        if name.startswith("aten.unsqueeze.") and isinstance(result,torch.Tensor):
            dim=int(args[1] if len(args)>1 else kwargs["dim"])%(x.ndim+1)
            expected=list(x.shape);expected.insert(dim,1)
            if list(result.shape)==expected:
                mm=copy.deepcopy(m)
                if "axis" in mm:mm["axis"]+=int(dim<=mm["axis"])
                if "axes" in mm:mm["axes"].insert(dim,[{"base":"unit","extent":1,"part":"whole"}])
                apply(result,mm,"insert_unit_axis",dimension=dim)
                return result
        if name.startswith("aten.squeeze.") and isinstance(result,torch.Tensor):
            dims=args[1] if len(args)>1 else kwargs.get("dim")
            selected=list(range(x.ndim)) if dims is None else [dims] if isinstance(dims,int) else list(dims)
            removed=sorted({int(dim)%x.ndim for dim in selected if x.shape[int(dim)%x.ndim]==1})
            if "axis" in m and m["axis"] in removed:return result
            expected=[int(size) for dim,size in enumerate(x.shape) if dim not in removed]
            if list(result.shape)==expected:
                mm=copy.deepcopy(m)
                if "axis" in mm:mm["axis"]-=sum(dim<mm["axis"] for dim in removed)
                if "axes" in mm:
                    if any(atom["base"] not in ("unit","batch","channel") or atom["extent"]!=1 for dim in removed for atom in mm["axes"][dim]):return result
                    mm["axes"]=[group for dim,group in enumerate(mm["axes"]) if dim not in removed]
                apply(result,mm,"remove_unit_axes",removed_dimensions=removed)
                return result
        if name.startswith("aten.movedim.") and isinstance(result,torch.Tensor):
            source=args[1];destination=args[2]
            source=[source] if isinstance(source,int) else list(source)
            destination=[destination] if isinstance(destination,int) else list(destination)
            source=[int(dim)%x.ndim for dim in source];destination=[int(dim)%x.ndim for dim in destination]
            if len(source)==len(destination) and len(set(source))==len(source) and len(set(destination))==len(destination):
                perm=[dim for dim in range(x.ndim) if dim not in source]
                for target,original in sorted(zip(destination,source)):perm.insert(target,original)
                if list(result.shape)==[int(x.shape[dim]) for dim in perm]:
                    mm=copy.deepcopy(m)
                    if "axis" in mm:mm["axis"]=perm.index(mm["axis"])
                    if "axes" in mm:mm["axes"]=[mm["axes"][dim] for dim in perm]
                    apply(result,mm,"move_axes",permutation=perm)
                    return result
        if name.startswith(("aten.permute","aten.transpose")) and isinstance(result,torch.Tensor):
            if name.startswith("aten.permute"):perm=[int(z)%x.ndim for z in args[1]]
            else:
                perm=list(range(x.ndim));a,b=int(args[1])%x.ndim,int(args[2])%x.ndim;perm[a],perm[b]=perm[b],perm[a]
            mm=copy.deepcopy(m)
            if "axes" in mm:mm["axes"]=[mm["axes"][i] for i in perm]
            if "axis" in mm:mm["axis"]=perm.index(mm["axis"])
            apply(result,mm,"axis_permutation",permutation=perm)
            return result
        if name.startswith(("aten.view","aten._unsafe_view","aten.reshape","aten.flatten")) and isinstance(result,torch.Tensor):
            mm=copy.deepcopy(m)
            if "axes" in mm:
                axes=self.reshape_axes(mm["axes"],result.shape)
                if axes is None:return result
                mm["axes"]=axes
            if "axis" in mm:
                old=mm["axis"];s=mm["sequence"]
                candidates=[i for i,size in enumerate(result.shape) if size==s and
                            math.prod(result.shape[:i])==math.prod(x.shape[:old]) and
                            math.prod(result.shape[i+1:])==math.prod(x.shape[old+1:])]
                if len(candidates)!=1:return result
                mm["axis"]=candidates[0]
            apply(result,mm,"reshape_preserves_order")
            return result
        if name.startswith("aten.cat") and isinstance(result,torch.Tensor):
            tensors=args[0];axis=int(args[1] if len(args)>1 else kwargs.get("dim",0))%result.ndim
            metas=[self.get(t) for t in tensors]
            # Concatenation along the observed sequence axis: all unknown parts are global.
            video=[(i,t,z) for i,(t,z) in enumerate(zip(tensors,metas)) if z and "axis" in z and z["axis"]==axis]
            if len(video)==1:
                i,t,z=video[0];mm=copy.deepcopy(z)
                mm["video_offset"]+=sum(int(t.shape[axis]) for t in tensors[:i])
                mm["global_suffix"]+=sum(int(t.shape[axis]) for t in tensors[i+1:])
                mm["sequence"]=int(result.shape[axis])
                apply(result,mm,"sequence_concat",input_shapes=[list(t.shape) for t in tensors],
                      video_input_index=i,video_offset=mm["video_offset"],global_suffix=mm["global_suffix"])
                self.get(result)["token_origin_chain"]=copy.deepcopy(self.get(result)["chain"])
            elif "axis" in m and axis==result.ndim-1 and axis!=m["axis"] and all(z is not None and self.known_equal(m,z) for z in metas):
                apply(result,m,"feature_concat")
            return result
        if name.startswith(("aten.mm.","aten.addmm.","aten.linear.")) and isinstance(result,torch.Tensor):
            for t,z in known:
                if "axis" in z and z["axis"]==t.ndim-2 and result.ndim==t.ndim and result.shape[:-1]==t.shape[:-1]:
                    apply(result,z,"rowwise_linear")
                    return result
        # Explicit safe elementwise, normalization and storage transformations only.
        pointwise=("aten.add.","aten.sub.","aten.mul.","aten.div.","aten.add_","aten.sub_","aten.mul_",
                   "aten.div_","aten.neg.","aten.pow.","aten.rsqrt.","aten.sqrt.","aten.exp.","aten.sigmoid.",
                   "aten.silu.","aten.gelu.","aten.relu.","aten.clone.","aten.detach.","aten._to_copy.",
                   "aten.to.dtype","aten.to.device","aten.alias.","aten.contiguous.","aten.native_layer_norm.","aten.layer_norm.",
                   "aten.rms_norm.","aten.where.","aten.copy_.","aten.sin.","aten.cos.")
        if name.startswith(pointwise):
            for out in outputs:
                if out.shape==x.shape:
                    if "axis" not in m or all("axis" not in z or self.known_equal(m,z) for _,z in known):
                        apply(out,m,"positionwise")
            return result
        if name=="aten.slice.Tensor" and isinstance(result,torch.Tensor) and "axis" in m:
            dim=int(args[1] if len(args)>1 else kwargs.get("dim",0))%x.ndim
            if dim==m["axis"]:
                begin=args[2] if len(args)>2 else kwargs.get("start")
                end=args[3] if len(args)>3 else kwargs.get("end")
                step=args[4] if len(args)>4 else kwargs.get("step",1)
                begin,end,step=slice(begin,end,step).indices(int(x.shape[dim]))
                first=m["video_offset"];last=first+m["video_tokens"]
                if step==1 and begin<=first and end>=last and result.shape[dim]==end-begin:
                    mm=copy.deepcopy(m);mm["video_offset"]-=begin
                    mm["sequence"]=end-begin;mm["global_suffix"]=mm["sequence"]-mm["video_offset"]-mm["video_tokens"]
                    apply(result,mm,"slice_retains_complete_video",dimension=dim,start=begin,end=end,step=step)
                    return result
        if name=="aten.select.int" and isinstance(result,torch.Tensor):
            dim=int(args[1])%x.ndim;index=int(args[2])
            if x.shape[dim]==1 and index in (0,-1) and ("axis" not in m or dim!=m["axis"]):
                expected=[int(size) for axis,size in enumerate(x.shape) if axis!=dim]
                if list(result.shape)==expected:
                    mm=copy.deepcopy(m)
                    if "axis" in mm:mm["axis"]-=int(dim<mm["axis"])
                    if "axes" in mm:
                        if any(atom["base"] not in ("unit","batch","channel") or atom["extent"]!=1 for atom in mm["axes"][dim]):return result
                        mm["axes"].pop(dim)
                    apply(result,mm,"select_singleton_axis",dimension=dim,index=index)
                    return result
        if name.startswith(("aten.split","aten.chunk","aten.unbind","aten.slice.","aten.select.")):
            # Only feature slicing is safe. Sequence slicing/reordering is rejected.
            dim=(int(args[2]) if name.startswith("aten.split") and len(args)>2 else
                 int(args[1]) if name.startswith("aten.slice.") and len(args)>1 else
                 int(args[1]) if name.startswith("aten.unbind") and len(args)>1 else
                 int(args[1]) if name.startswith("aten.select.") and len(args)>1 else -1)%x.ndim
            if "axis" in m and dim!=m["axis"]:
                for out in outputs:
                    if out.ndim==x.ndim and out.shape[m["axis"]]==m["sequence"]:
                        apply(out,m,"feature_slice",dimension=dim)
            return result
        self.unsupported[name]=self.unsupported.get(name,0)+1
        simple=[]
        for i,value in enumerate(args):
            if value is None or isinstance(value,(int,float,bool,str)):simple.append({"argument":i,"value":value})
            elif isinstance(value,(tuple,list)) and all(isinstance(z,(int,float,bool,str)) for z in value):
                simple.append({"argument":i,"value":list(value)})
        self.event("unhandled_operation",op=name,known_inputs=[{"shape":list(t.shape),"axis":z.get("axis"),"axes":z.get("axes")} for t,z in known],
                   output_shapes=[list(t.shape) for t in outputs],scalar_arguments=simple)
        return result
    def capture_evidence(self,q,k,v):
        if self.observer_errors:
            return {"verified":False,"reason":"observer metadata error; native operations continued",
                    "observer_errors":self.observer_errors[:10]}
        metas=[self.get(t) for t in (q,k,v)]
        if not all(m and "axis" in m for m in metas):
            return {"verified":False,"reason":"Q/K/V token lineage missing",
                    "known_qkv":[None if m is None else {k:v for k,v in m.items() if k!="chain"} for m in metas]}
        m=metas[0]
        same=all(self.known_equal(m,n) for n in metas) and m["axis"]==2
        prefix=same and m.get("video_source_verified",False) and m["global_suffix"]==0 and m["video_offset"]+m["video_tokens"]==q.shape[2]
        return {"verified":bool(prefix),"grid":m["grid"],"prefix_tokens":m["video_offset"],
                "global_suffix":m["global_suffix"],"video_tokens":m["video_tokens"],
                "reason":"verified exact operation lineage" if prefix else "non-prefix globals or differing QKV token order",
                "grid_observations":m["grid_chain"],
                "token_observations":[{"tensor":name,"root_origin":z.get("origin"),"origin":z.get("token_origin_chain",z["grid_chain"]),"operations":z["chain"]}
                                      for name,z in zip(("q","k","v"),metas)],
                "root_argument":m["root_argument"]}
