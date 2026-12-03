#!/usr/bin/env python3
"""NEW corrected-method measurements; never a replacement of historical raw logs.
Select one GPU with CUDA_VISIBLE_DEVICES.
No model weights or compressed payload files are saved.
"""
import os,sys,ast,json,time,math,types,hashlib
from pathlib import Path
from typing import Tuple
import torch
from safetensors import safe_open
from release_paths import checkpoint_path, checkpoint_shard
BASE=Path(__file__).resolve().parents[1]
(BASE/"results").mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
torch.set_grad_enabled(False)
torch.cuda.set_device(0)
torch.cuda.set_per_process_memory_fraction(.20,0)
torch.backends.cuda.matmul.allow_tf32=False
torch.set_float32_matmul_precision("highest")
verification={"near_boundary_pairs":0}
def boundary_verify(Wsub,C,dist,eps2,Wnorm,Cnorm,dot):
    tol=(8*torch.finfo(torch.float32).eps)*(Wnorm[:,None]+Cnorm[None,:]+2*dot.abs())
    rr,cc=torch.where((dist-eps2).abs()<=tol)
    if rr.numel():
        dist[rr,cc]=((Wsub[rr].float()-C[cc].float())**2).sum(1)
        verification["near_boundary_pairs"]+=int(rr.numel())
    return dist
core_path=BASE.parent/"compression_core.py"
original=core_path.read_text()
assert original.count("dot = torch.matmul(Wsub, C.t()).float()")==1
updated=original.replace("dot = torch.matmul(Wsub, C.t()).float()","dot = torch.matmul(Wsub.float(), C.t().float())")
old="            dist = (Wnorm[:, None] + Cnorm[None, :] - 2.0 * dot)"
assert updated.count(old)==1
updated=updated.replace(old,old+"\n            dist = boundary_verify(Wsub, C, dist, eps2, Wnorm, Cnorm, dot)")
old_stats='"mu": mu.half(), "sigma": sigma.half(),'
assert updated.count(old_stats)==1
updated=updated.replace(old_stats,'"mu": mu.float(), "sigma": sigma.float(),')
core=types.ModuleType("compression_core_corrected_audit")
core.__dict__["boundary_verify"]=boundary_verify
exec(compile(updated,str(core_path)+" [audit FP32 variant]","exec"),core.__dict__)
original_patch=core.choose_patch_groups_capped
def cap_strict(err_gk,target_max_abs,target_mean_abs,target_rmse,max_patch_ratio,relax_factor=1.5,max_relax_iters=12):
    budget=max(0,min(err_gk.shape[0],int(max_patch_ratio*err_gk.shape[0])))
    if budget==0:
        return torch.zeros(err_gk.shape[0],device=err_gk.device,dtype=torch.bool),{"tmax":float(target_max_abs),"tmean":float(target_mean_abs),"trmse":float(target_rmse)},{"budget_groups":0,"patched_groups":0,"patched_ratio":0.0,"remain_max_abs":float(err_gk.abs().max().item()),"remain_mean_abs":float(err_gk.abs().mean().item()),"remain_rmse":float(err_gk.square().mean().sqrt().item()),"relax_steps":0}
    return original_patch(err_gk,target_max_abs,target_mean_abs,target_rmse,max_patch_ratio,relax_factor,max_relax_iters)
core.choose_patch_groups_capped=cap_strict
source=(BASE.parent/"analysis.py").read_text()
tree=ast.parse(source)
env={"torch":torch,"core":core,"Tuple":Tuple,"boundary_verify":boundary_verify}
for node in tree.body:
    if isinstance(node,ast.FunctionDef) and node.name in {"prepare_groups","search_theta_firsthit_raw_chunked","search_theta_argmin_dist_chunked"}:
        piece=ast.get_source_segment(source,node)
        piece=piece.replace("dot = torch.matmul(Wsub, C.t()).float()","dot = torch.matmul(Wsub.float(), C.t().float())")
        if node.name=="search_theta_firsthit_raw_chunked":
            assert old.strip() in piece
            piece=piece.replace(old,old+"\n            dist = boundary_verify(Wsub, C, dist, eps2, Wnorm, Cnorm, dot)")
        exec(compile(piece,"analysis.py [audit FP32 variant]","exec"),env)
with safe_open(checkpoint_shard("llama3", "model.layers.10.self_attn.q_proj.weight"),framework="pt",device="cpu") as f:
    W=f.get_tensor("model.layers.10.self_attn.q_proj.weight").cuda()
def bytes_rec(x):
    if torch.is_tensor(x):return x.numel()*x.element_size()
    if isinstance(x,dict):return sum(bytes_rec(y) for y in x.values())
    if isinstance(x,(list,tuple)):return sum(bytes_rec(y) for y in x)
    return 0
def stats(a,b):
    e=a.float()-b.float()
    return {"rmse":float(e.square().mean().sqrt().item()),"mae":float(e.abs().mean().item()),"max_abs":float(e.abs().max().item()),"different_elements":int((a!=b).sum().item())}
result={"measurement_kind":"new corrected algorithm/precision run, not historical data recovery","source_sha256":hashlib.sha256(original.encode()).hexdigest(),"corrections":["FP32 matmul with TF32 disabled","near-epsilon comparisons directly verified with FP32 squared differences","mu and sigma kept as FP32 in payload","patch cap zero immediately yields zero patches"],"caveat":"The positive-cap patch selector remains the original heuristic; this is not a claim that all original MAE/RMSE constraints are feasible.","device":torch.cuda.get_device_name(),"visible_gpu":os.environ.get("CUDA_VISIBLE_DEVICES"),"torch":torch.__version__,"matrix":"Meta-Llama-3-8B layer10 self_attn.q_proj","shape":list(W.shape),"seed":3047}
print(json.dumps({"event":"loaded","metadata":result}),flush=True)
Vg,_=env["prepare_groups"](W,K=4,scale_mode="rowcol",scale_iters=1,scale_eps=1e-6)
torch.manual_seed(3047);mu=Vg.float().mean(0);sigma=Vg.float().std(0)+1e-6
x0=torch.rand(4,device="cuda");alpha=torch.rand(4,device="cuda");alpha=alpha/(alpha.norm()+1e-12)
torch.cuda.synchronize();t0=time.perf_counter()
theta,found=env["search_theta_firsthit_raw_chunked"](Vg,mu,sigma,x0,alpha,16384,4096,.18,64,8192)
torch.cuda.synchronize();elapsed=time.perf_counter()-t0
sel=theta[found];C=core.code_from_theta(sel,mu,sigma,x0,alpha).float();dist=((Vg[found].float()-C)**2).sum(1)
micro={"G":Vg.shape[0],"K":4,"U":16384,"B":4096,"eps":.18,"refine_R":64,"hit_groups":int(found.sum().item()),"hit_ratio":float(found.float().mean().item()),"hit_median":int(sel.median().item()),"hit_mean":float(sel.float().mean().item()),"hit_max":int(sel.max().item()),"selected_true_distance_exceeds_epsilon_count":int((dist>.18**2).sum().item()),"max_true_hit_distance":float(dist.max().sqrt().item()),"search_seconds":elapsed,"direct_boundary_verified_pair_count":verification["near_boundary_pairs"]}
argtheta,_=env["search_theta_argmin_dist_chunked"](Vg,mu,sigma,x0,alpha,16384,4096,8192)
fulltheta=torch.where(found,theta,argtheta);enc,nbytes=core.encode_theta_best(fulltheta,16384)
micro["full_first_stage_index_stream"]={"codec":enc["codec"],"k_or_m":enc.get("k",enc.get("m")),"bytes":nbytes,"bits_per_group":nbytes*8/Vg.shape[0]}
result["micro"]=micro
print(json.dumps({"event":"micro_complete","result":micro}),flush=True)
del Vg,theta,found,sel,C,dist,argtheta,fulltheta,enc
cfg=dict(K=4,U=16384,B=4096,eps_list=[.15,.08,.05],refine_list=[64,64,64],seed=3047,group_subchunk=8192,target_max_abs=.004,target_mean_abs=.0005,target_rmse=.0008,max_patch_ratio=.15,scale_mode="rowcol",scale_iters=1,scale_eps=1e-6)
orig_code=core.code_from_theta;capture={}
def capture_code(*args,**kwargs):
    C=orig_code(*args,**kwargs)
    if "csum" not in capture:capture["csum"]=C.float().clone()
    else:capture["csum"].add_(C.float())
    return C
core.code_from_theta=capture_code
torch.cuda.synchronize();t0=time.perf_counter()
payload=core.compress_matrix(W2d=W,**cfg)
torch.cuda.synchronize();elapsed=time.perf_counter()-t0
core.code_from_theta=orig_code
base=(capture["csum"].half().reshape(W.shape).float()*payload["row_scale"][:,None].float()*payload["col_scale"][None,:].float()).half()
enc_ref=base.clone().reshape(-1,4);idx=payload["patch"]["out_idx"].long()
if idx.numel():enc_ref[idx]=(enc_ref[idx].float()+payload["patch"]["corr"].float()).half()
enc_ref=enc_ref.reshape(W.shape)
decoded=core.decode_matrix(payload,torch.device("cuda"))
quality={"cfg":cfg,"patch_stats_encoder_unpatched_only":payload["patch_stats"],"tensor_bytes":bytes_rec(payload),"payload_MiB":bytes_rec(payload)/2**20,"byte_breakdown":{"theta":sum(bytes_rec(s["encoded"]) for s in payload["stages"]),"patch":bytes_rec(payload["patch"]),"scales":bytes_rec(payload["row_scale"])+bytes_rec(payload["col_scale"]),"stats_orbit":sum(bytes_rec({k:s[k] for k in ("mu","sigma","x0","alpha")}) for s in payload["stages"])},"codecs":[{k:v for k,v in s["encoded"].items() if not torch.is_tensor(v)} for s in payload["stages"]],"encoder_vs_decoder":stats(enc_ref,decoded),"decoded_fp16_vs_original":stats(decoded,W),"deployed_bf16_vs_original":stats(decoded.to(W.dtype),W),"compression_seconds_with_diagnostics":elapsed,"peak_gpu_allocated_MiB":torch.cuda.max_memory_allocated()/2**20}
quality["targets_satisfied_decoded_fp16"]={"max_abs":quality["decoded_fp16_vs_original"]["max_abs"]<=.004,"mae":quality["decoded_fp16_vs_original"]["mae"]<=.0005,"rmse":quality["decoded_fp16_vs_original"]["rmse"]<=.0008}
quality["targets_satisfied_deployed_bf16"]={"max_abs":quality["deployed_bf16_vs_original"]["max_abs"]<=.004,"mae":quality["deployed_bf16_vs_original"]["mae"]<=.0005,"rmse":quality["deployed_bf16_vs_original"]["rmse"]<=.0008}
result["K4_quality_3stage"]=quality
selected,targets,pstats=core.choose_patch_groups_capped(torch.ones((1,4),device="cuda"),.004,0,0,0)
result["strict_zero_cap_test"]={"selected":selected.tolist(),"stats":pstats}
path=BASE/"results"/"compression_corrected_probe.json"
path.write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps({"event":"complete","output":str(path),"result":result}),flush=True)
