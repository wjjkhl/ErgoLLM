#!/usr/bin/env python3
import sys, os, json, time, gc, hashlib, inspect, math
from pathlib import Path
from release_paths import checkpoint_path, checkpoint_shard
os.environ.setdefault("OMP_NUM_THREADS","4")
import torch
from safetensors import safe_open
BASE=Path(__file__).resolve().parents[1]
(BASE/"results").mkdir(parents=True, exist_ok=True)
sys.path.insert(0,str(BASE.parent))
import compression_core as core
torch.set_num_threads(4)
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32=True
torch.cuda.set_device(0)
torch.cuda.set_per_process_memory_fraction(0.20,0)
DEVICE=torch.device("cuda:0")
OUTPUT=BASE/"results"/"compression_matrix_probe.json"
KEY="model.layers.10.self_attn.q_proj.weight"
SHARD=checkpoint_shard("llama3", "model.layers.10.self_attn.q_proj.weight")
with safe_open(SHARD,framework="pt",device="cpu") as f:
    W=f.get_tensor(KEY).to(DEVICE)
print(json.dumps({"event":"loaded","shape":list(W.shape),"dtype":str(W.dtype),"cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),"allocated_MiB":torch.cuda.memory_allocated()/2**20}),flush=True)

def bytes_rec(x):
    if torch.is_tensor(x): return x.numel()*x.element_size()
    if isinstance(x,dict): return sum(bytes_rec(y) for y in x.values())
    if isinstance(x,(list,tuple)): return sum(bytes_rec(y) for y in x)
    return 0

def error_stats(a,b):
    e=a.float()-b.float()
    result={"rmse":float(torch.sqrt((e*e).mean()).item()),"mae":float(e.abs().mean().item()),"max_abs":float(e.abs().max().item()),"different_elements":int((a!=b).sum().item())}
    del e
    return result

basecfg=dict(K=4,U=16384,B=4096,eps_list=[0.15,0.08,0.05],refine_list=[64,64,64],seed=3047,group_subchunk=8192,target_max_abs=0.004,target_mean_abs=5e-4,target_rmse=8e-4,max_patch_ratio=0.15,scale_mode="rowcol",scale_iters=1,scale_eps=1e-6)
configs=[
 ("K4_quality_3stage_seed3047",dict()),
 ("K4_quality_3stage_seed3117",dict(seed=3117)),
 ("K4_size_2stage_seed3117",dict(seed=3117,eps_list=[0.18,0.10],refine_list=[64,64],target_max_abs=0.02,target_mean_abs=0.002,target_rmse=0.005,max_patch_ratio=0.05,scale_mode="row")),
 ("K8_quality_3stage_seed3117",dict(seed=3117,K=8)),
 ("K8_quality_2stage_seed3117",dict(seed=3117,K=8,eps_list=[0.15,0.08],refine_list=[64,64])),
 ("K4_quality_2stage_seed3117",dict(seed=3117,eps_list=[0.15,0.08],refine_list=[64,64])),
]
result={"source":"current project snapshot, not a replacement estimate for full-model evaluation","source_core_sha256":hashlib.sha256((BASE.parent/"compression_core.py").read_bytes()).hexdigest(),"model_shard":SHARD,"tensor_key":KEY,"original_dtype":str(W.dtype),"shape":list(W.shape),"device":torch.cuda.get_device_name(),"torch":torch.__version__,"cuda":torch.version.cuda,"configs":[]}
orig_search=core.search_theta_firsthit_chunked
orig_code=core.code_from_theta
signature=inspect.signature(orig_search)
active={"capture":False}
for name,updates in configs:
    cfg=dict(basecfg); cfg.update(updates)
    stage_infos=[]; capture={}
    def search_wrapper(*args,**kwargs):
        ba=signature.bind(*args,**kwargs); ba.apply_defaults(); a=ba.arguments
        torch.cuda.synchronize(); t0=time.perf_counter()
        theta=orig_search(*args,**kwargs)
        torch.cuda.synchronize(); search_s=time.perf_counter()-t0
        C=orig_code(theta,a["mu"],a["sigma"],a["x0"],a["alpha"]).float()
        R=a["Wg"].float()
        true_dist=((R-C)**2).sum(1)
        # Exact selected codeword dot, rounded to FP16 as in the matrix-product output.
        dot_half=(R*C).sum(1).half().float()
        proxy=(R*R).sum(1)+(C*C).sum(1)-2*dot_half
        eps2=float(a["eps"])**2
        true_hit=true_dist<=eps2; proxy_hit=proxy<=eps2
        info={"search_seconds":search_s,"mu_fp32":a["mu"].tolist(),"sigma_fp32":a["sigma"].tolist(),"mu_fp16_rounding_max":float((a["mu"]-a["mu"].half().float()).abs().max().item()),"sigma_fp16_rounding_max":float((a["sigma"]-a["sigma"].half().float()).abs().max().item()),"theta_mean":float(theta.float().mean().item()),"theta_median":int(theta.median().item()),"theta_min":int(theta.min().item()),"theta_max":int(theta.max().item()),"selected_true_within_epsilon_ratio":float(true_hit.float().mean().item()),"selected_fp16_dot_proxy_within_epsilon_ratio":float(proxy_hit.float().mean().item()),"selected_fp16_dot_proxy_false_hit_count":int((proxy_hit&~true_hit).sum().item()),"selected_fp16_dot_proxy_negative_distance_count":int((proxy<0).sum().item()),"true_selected_residual_rmse":float(torch.sqrt(true_dist.mean()/cfg["K"]).item())}
        stage_infos.append(info)
        del R,C,true_dist,dot_half,proxy,true_hit,proxy_hit
        return theta
    def code_wrapper(*args,**kwargs):
        C=orig_code(*args,**kwargs)
        if active["capture"]:
            if "csum" not in capture: capture["csum"]=C.float().clone()
            else: capture["csum"].add_(C.float())
        return C
    core.search_theta_firsthit_chunked=search_wrapper
    core.code_from_theta=code_wrapper
    active["capture"]=True
    print(json.dumps({"event":"start","name":name,"cfg":cfg}),flush=True)
    torch.cuda.synchronize(); t0=time.perf_counter()
    payload=core.compress_matrix(W2d=W,**cfg)
    torch.cuda.synchronize(); compression_s=time.perf_counter()-t0
    active["capture"]=False
    core.search_theta_firsthit_chunked=orig_search
    core.code_from_theta=orig_code
    enc_base=(capture["csum"].half().reshape(W.shape).float()*payload["row_scale"][:,None].float()*payload["col_scale"][None,:].float()).half()
    enc_with_patch=enc_base.clone().reshape(-1,cfg["K"])
    idx=payload["patch"]["out_idx"].long()
    if idx.numel(): enc_with_patch[idx]=(enc_with_patch[idx].float()+payload["patch"]["corr"].float()).half()
    enc_with_patch=enc_with_patch.reshape(W.shape)
    torch.cuda.synchronize(); t0=time.perf_counter()
    decoded=core.decode_matrix(payload,DEVICE)
    torch.cuda.synchronize(); decode_s=time.perf_counter()-t0
    parts={"theta":sum(bytes_rec(s["encoded"]) for s in payload["stages"]),"patch":bytes_rec(payload["patch"]),"scales":bytes_rec(payload["row_scale"])+bytes_rec(payload["col_scale"]),"stats_orbit":sum(bytes_rec({k:s[k] for k in ("mu","sigma","x0","alpha")}) for s in payload["stages"])}
    for info,st in zip(stage_infos,payload["stages"]):
        info["codec"]={k:v for k,v in st["encoded"].items() if not torch.is_tensor(v)}
        info["encoded_bytes"]=bytes_rec(st["encoded"])
    rec={"name":name,"cfg":cfg,"groups":payload["padded_N"]//cfg["K"],"patch_stats_encoder_unpatched_only":payload["patch_stats"],"targets_used":payload["targets_used"],"stage_stats":stage_infos,"compression_seconds_instrumented":compression_s,"search_seconds_sum":sum(s["search_seconds"] for s in stage_infos),"decode_seconds":decode_s,"encoder_reference_vs_original":error_stats(enc_with_patch,W),"decoded_fp16_vs_original":error_stats(decoded,W),"deployed_bf16_vs_original":error_stats(decoded.to(W.dtype),W),"encoder_vs_decoder":error_stats(enc_with_patch,decoded),"tensor_bytes":bytes_rec(payload),"tensor_byte_breakdown":parts,"linear_payload_ratio":bytes_rec(payload)/(W.numel()*2),"linear_storage_saving":1-bytes_rec(payload)/(W.numel()*2),"peak_gpu_allocated_MiB":torch.cuda.max_memory_allocated()/2**20}
    if idx.numel():
        rec["decoded_patched_blocks_vs_original"]=error_stats(decoded.reshape(-1,cfg["K"])[idx],W.reshape(-1,cfg["K"])[idx])
    result["configs"].append(rec)
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"event":"complete","result":rec}),flush=True)
    del payload,enc_base,enc_with_patch,decoded,idx,capture,stage_infos
    gc.collect(); torch.cuda.empty_cache()
print(json.dumps({"event":"finished","output":str(OUTPUT)}),flush=True)
