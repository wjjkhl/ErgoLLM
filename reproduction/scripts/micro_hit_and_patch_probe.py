#!/usr/bin/env python3
import os,sys,ast,json,time,math
from pathlib import Path
from typing import Tuple
import torch
from safetensors import safe_open
from release_paths import checkpoint_path, checkpoint_shard
BASE=Path(__file__).resolve().parents[1]
(BASE/"results").mkdir(parents=True, exist_ok=True)
sys.path.insert(0,str(BASE.parent))
import compression_core as core
torch.set_num_threads(4)
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32=True
torch.cuda.set_device(0)
torch.cuda.set_per_process_memory_fraction(0.20,0)
src=(BASE.parent/"analysis.py").read_text()
tree=ast.parse(src)
names={"prepare_groups","search_theta_firsthit_raw_chunked","search_theta_argmin_dist_chunked"}
sub=ast.Module(body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names],type_ignores=[])
env={"torch":torch,"core":core,"Tuple":Tuple}
exec(compile(sub,"source_snapshot/analysis.py","exec"),env)
with safe_open(checkpoint_shard("llama3", "model.layers.10.self_attn.q_proj.weight"),framework="pt",device="cpu") as f:
 W=f.get_tensor("model.layers.10.self_attn.q_proj.weight").cuda()
out={"matrix":"LLaMA3-8B layer10 q_proj","shape":list(W.shape),"K":4,"U":16384,"B":4096,"eps":0.18,"scale_mode":"rowcol","seed":3047,"source":"AST-extracted unmodified functions from analysis.py","hits":[]}
Vg,meta=env["prepare_groups"](W,K=4,scale_mode="rowcol",scale_iters=1,scale_eps=1e-6)
torch.manual_seed(3047)
mu=Vg.float().mean(0); sigma=Vg.float().std(0)+1e-6
x0=torch.rand(4,device="cuda",dtype=torch.float32);alpha=torch.rand(4,device="cuda",dtype=torch.float32);alpha=alpha/(alpha.norm()+1e-12)
prior=None
for refine in (64,0):
 torch.cuda.synchronize();t0=time.perf_counter()
 theta,found=env["search_theta_firsthit_raw_chunked"](Vg,mu,sigma,x0,alpha,U=16384,B=4096,eps=0.18,refine_R=refine,group_subchunk=8192)
 torch.cuda.synchronize();elapsed=time.perf_counter()-t0
 sel=theta[found]
 C=core.code_from_theta(sel,mu,sigma,x0,alpha).float()
 dist=((Vg[found].float()-C)**2).sum(1)
 rec={"refine_R":refine,"time_s":elapsed,"groups":Vg.shape[0],"found_groups":int(found.sum().item()),"hit_ratio":float(found.float().mean().item()),"theta_hit_median":int(sel.median().item()),"theta_hit_mean":float(sel.float().mean().item()),"theta_hit_max":int(sel.max().item()),"selected_codeword_true_distance_exceeds_epsilon_count":int((dist>0.18**2).sum().item()),"selected_codeword_true_distance_exceeds_epsilon_fraction_of_hits":float((dist>0.18**2).float().mean().item()),"max_selected_true_distance":float(dist.max().sqrt().item()),"bits_required_for_max_selected_index":int(math.ceil(math.log2(int(sel.max().item())+1)))}
 if prior is not None:
  rec["indices_different_from_refine64"]=int((theta!=prior).sum().item())
 else:prior=theta.clone()
 out["hits"].append(rec)
 print(json.dumps(rec),flush=True)
 del C,dist,sel,theta,found
theta_a,_=env["search_theta_argmin_dist_chunked"](Vg,mu,sigma,x0,alpha,U=16384,B=4096,group_subchunk=8192)
theta_final=torch.where(prior>=0,prior,theta_a)
enc,nbytes=core.encode_theta_best(theta_final,16384)
out["full_stage_index_encoding"]={"codec":enc["codec"],"k_or_m":enc.get("k",enc.get("m")),"bytes":nbytes,"bits_per_group":nbytes*8/Vg.shape[0],"payload_reduction_factor_for_single_stage":Vg.shape[0]*4*2/nbytes,"caveat":"single-stage theta payload only; excludes later stages, patch, scales, stats and untouched model parameters"}
tests=[]
for name,err,tmax,tmean,trmse,cap in [
 ("zero_cap_exceeded",torch.ones((1,4),device="cuda"),0.004,0.0,0.0,0.0),
 ("mean_rmse_unsatisfied_at_cap",torch.full((10,4),0.1,device="cuda"),10.0,0.001,0.001,0.1),
 ("overpatch_uses_entire_budget",torch.full((10,4),0.1,device="cuda"),10.0,0.095,0.0,0.5),
]:
 selected,targets,stats=core.choose_patch_groups_capped(err,tmax,tmean,trmse,cap)
 patched=err.clone();patched[selected]=0
 rec={"name":name,"original_error":err.tolist(),"requested":{"max_abs":tmax,"mae":tmean,"rmse":trmse,"cap":cap},"targets_used":targets,"patch_stats":stats,"after_exact_patch_global_mae":float(patched.abs().mean().item()),"after_exact_patch_global_rmse":float((patched.square().mean()).sqrt().item())}
 tests.append(rec)
out["patch_function_tests"]=tests
path=BASE/"results"/"micro_hit_and_patch_probe.json"
path.write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out),flush=True)
