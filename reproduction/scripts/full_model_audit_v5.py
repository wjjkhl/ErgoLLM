#!/usr/bin/env python3
"""Frozen-original compression plus separately verified GSM8K-5shot / TruthfulQA BLEU."""
import os, sys, json, time, math, gc, argparse, hashlib, io, platform, subprocess, importlib.metadata
from pathlib import Path
from release_paths import checkpoint_path, checkpoint_shard
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent))
sys.path.insert(0,str(ROOT/"scripts"))
for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[key] = "1"
from audit_gsm5_support import OwnedRun, five_shot_protocol, run_and_publish_gsm5
from audit_tqa_bleu_support import tqa_protocol, observe_tqa_implementation, run_and_publish_tqa
RUN = None
import torch
import compression_core as core

def tb(x):
    if torch.is_tensor(x): return x.numel()*x.element_size()
    if isinstance(x,dict): return sum(tb(v) for v in x.values())
    if isinstance(x,(list,tuple)): return sum(tb(v) for v in x)
    return 0

def write_json(path,obj):
    if RUN is None or Path(path).resolve() != RUN.report_path:
        raise RuntimeError("Refusing an unowned report path")
    RUN.write(obj)

def metrics(diff):
    x=diff.float()
    return dict(sse=float((x*x).sum(dtype=torch.float64).item()),
                sae=float(x.abs().sum(dtype=torch.float64).item()),
                max_abs=float(x.abs().max().item()),n=x.numel())

def config(a):
    quality=a.profile=="quality"
    eps=([.15,.08,.05][:a.stages] if a.stages else [.15,.08,.05]) if quality else [.18,.10]
    return dict(K=a.K,U=16384,B=4096,eps_list=eps,refine_list=[64]*len(eps),seed=3047,
        group_subchunk=a.group_subchunk,target_max_abs=.004 if quality else .02,
        target_mean_abs=.0005 if quality else .002,target_rmse=.0008 if quality else .005,
        max_patch_ratio=.15 if quality else .05,scale_mode="rowcol" if quality else "row",
        scale_iters=1,scale_eps=1e-6)

def main():
    global RUN
    ap=argparse.ArgumentParser()
    ap.add_argument("--model-label",choices=["llama2","llama3","opt"],required=True)
    ap.add_argument("--K",type=int,choices=[4,8],required=True)
    ap.add_argument("--profile",choices=["quality","size"],required=True)
    ap.add_argument("--stages",type=int,default=0,choices=[0,1,2,3])
    ap.add_argument("--group-subchunk",type=int,default=32768,choices=[8192,16384,32768,65536])
    ap.add_argument("--dtype",choices=["float16","bfloat16"],default="float16")
    ap.add_argument("--run-label",required=True)
    ap.add_argument("--tasks",nargs="*",default=["piqa","hellaswag","arc_easy","openbookqa","winogrande"])
    ap.add_argument("--batch-size",type=int,default=4)
    ap.add_argument("--no-eval",action="store_true")
    ap.add_argument("--memory-fraction",type=float,default=.26)
    ap.add_argument("--memory-gib",type=float,default=30.0)
    ap.add_argument("--truthfulqa-bleu",action="store_true",
                    help="Before optional GSM8K-5shot, run full817 standard TQA generation: seed1234,batch16,maxgen256,all raw samples.")
    ap.add_argument("--gsm8k-five-shot",action="store_true",
                    help="After zero-shot tasks, evaluate full GSM8K 5-shot: seed1234, batch16, log_samples=True.")
    a=ap.parse_args()
    if (a.gsm8k_five_shot or a.truthfulqa_bleu) and (a.no_eval or a.dtype != "float16"):
        ap.error("Additional generation evaluations require FP16 and cannot use --no-eval")
    if a.truthfulqa_bleu and "truthfulqa_gen" in a.tasks:
        ap.error("Use --truthfulqa-bleu alone for TQA; do not duplicate it in --tasks")
    if not (0 < a.memory_fraction <= 1) or a.batch_size < 1 or a.memory_gib <= 0:
        ap.error("memory-fraction must be in (0,1]; memory-gib and batch-size must be positive")
    assert "/" not in a.run_label
    assert Path(core.__file__).resolve()==(ROOT.parent/"compression_core.py").resolve()
    for task in a.tasks:
        if (ROOT/"results"/(a.run_label+"_eval_"+task+".json")).exists():
            raise RuntimeError("Evaluation output already exists")
    owned_outputs=[ROOT/"logs"/(a.run_label+"_matrices.jsonl")]
    owned_outputs += [ROOT/"results"/(a.run_label+"_eval_"+task+".json") for task in a.tasks]
    if a.gsm8k_five_shot:
        owned_outputs.append(ROOT/"results"/(a.run_label+"_eval_gsm8k_5shot.json"))
    if a.truthfulqa_bleu:
        owned_outputs.append(ROOT/"results"/(a.run_label+"_eval_truthfulqa_gen.json"))
    RUN=OwnedRun(ROOT,a.run_label,owned_outputs,__file__)
    RUN.reserve({"status":"initializing","run_label":a.run_label,"cli":sys.argv,
                 "extra_protocol":five_shot_protocol() if a.gsm8k_five_shot else None,
                 "tqa_protocol":tqa_protocol() if a.truthfulqa_bleu else None})
    if a.truthfulqa_bleu:
        observe_tqa_implementation()
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Expose exactly one assigned GPU with CUDA_VISIBLE_DEVICES")
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    total_gpu_memory=torch.cuda.get_device_properties(0).total_memory
    effective_memory_fraction=min(a.memory_fraction,a.memory_gib*1024**3/total_gpu_memory)
    torch.cuda.set_per_process_memory_fraction(effective_memory_fraction)
    paths={"llama2":checkpoint_path("llama2"),
           "llama3":checkpoint_path("llama3"),"opt":checkpoint_path("opt")}
    path=paths[a.model_label]; cfg=config(a)
    out=ROOT/"results"/(a.run_label+".json")
    journal=ROOT/"logs"/(a.run_label+"_matrices.jsonl")
    # All report/journal/evaluation outputs were checked and this report was reserved exclusively.
    started=time.time()
    report={"status":"loading","run_label":a.run_label,"model_path":path,"dtype":a.dtype,"cfg":cfg,
        "run_instance_id":RUN.instance_id,
        "extra_protocol":five_shot_protocol() if a.gsm8k_five_shot else None,
        "tqa_protocol":tqa_protocol() if a.truthfulqa_bleu else None,
        "generation_support_sha256":hashlib.sha256((ROOT/"scripts/audit_tqa_bleu_support.py").read_bytes()).hexdigest(),
        "allocator_memory_cap":{"requested_gib":a.memory_gib,"requested_fraction":a.memory_fraction,
                                "effective_fraction":effective_memory_fraction,"effective_limit_bytes":int(total_gpu_memory*effective_memory_fraction)},
        "seed_rule":"3047 + matrix index in core.iter_model_2d_matrices",
        "cli":sys.argv,"tasks":a.tasks,"actual_core_import_path":core.__file__,"audit_eval_sha256_at_start":hashlib.sha256((ROOT/"scripts/audit_eval.py").read_bytes()).hexdigest(),
        "source_sha256":hashlib.sha256((ROOT.parent/"compression_core.py").read_bytes()).hexdigest(),
        "config_sha256":hashlib.sha256((Path(path)/"config.json").read_bytes()).hexdigest(),
        "gpu":torch.cuda.get_device_name(0),"CUDA_VISIBLE_DEVICES":os.environ.get("CUDA_VISIBLE_DEVICES"),
        "versions":{n:importlib.metadata.version(n) for n in ["torch","transformers","datasets","lm_eval","safetensors"]},
        "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"start_unix":started,"notes":["Shared GPU; wall-time is not an isolated performance benchmark.",
         "All original model files are read-only. Compressed tensors are decoded in memory and then released.",
         "No checkpoint retained. Tensor payload excludes Python scalar metadata; serialized payload is reported separately.",
         "Model weights outside core.iter_model_2d_matrices stay uncompressed and are included in full-model accounting."]}
    write_json(out,report)
    print("START",json.dumps(report),flush=True)
    dtype=getattr(torch,a.dtype)
    model, tokenizer=core.load_model(path,torch_dtype=dtype,device_map="cuda")
    mats=list(core.iter_model_2d_matrices(model))
    assert len(mats)==(192 if a.model_label=="opt" else 224), "Unexpected matrix count"
    assert torch.cuda.device_count()==1, "Expose exactly one assigned GPU"
    assert all(w.device.type=="cuda" and w.dtype==dtype for _,_,w in mats)
    total_n=sum(p.numel() for p in model.parameters())
    linear_n=sum(w.numel() for _,_,w in mats)
    report.update(status="compressing",total_unique_parameters=total_n,compressed_linear_parameters=linear_n,
       omitted_parameters=total_n-linear_n,matrix_count=len(mats),load_seconds=time.time()-started,
       fp16_full_bytes=total_n*2,fp16_linear_bytes=linear_n*2,omitted_fp16_bytes=(total_n-linear_n)*2,
       resident_parameter_bytes_before=sum(p.numel()*p.element_size() for p in model.parameters()))
    write_json(out,report)
    records=[]; totals={"theta_bytes":0,"patch_bytes":0,"scale_bytes":0,"stats_bytes":0,"tensor_payload_bytes":0,
        "serialized_payload_bytes":0,"groups":0,"patched_groups":0,"sse":0.0,"sae":0.0,"max_abs":0.0,
        "loaded_sse":0.0,"loaded_sae":0.0,"loaded_max_abs":0.0,"n":0,"encode_seconds":0.0,"decode_seconds":0.0}
    for idx,(layer,name,w) in enumerate(mats):
        kwargs=dict(cfg);kwargs["seed"]=cfg["seed"]+idx
        torch.cuda.synchronize(); t=time.perf_counter()
        payload=core.compress_matrix(w,**kwargs)
        torch.cuda.synchronize(); enc_sec=time.perf_counter()-t
        torch.cuda.synchronize(); t=time.perf_counter()
        decoded=core.decode_matrix(payload,w.device)
        torch.cuda.synchronize(); dec_sec=time.perf_counter()-t
        orig=w.detach().float()
        err=metrics(decoded.float()-orig)
        loaded=decoded.to(w.dtype)
        loaded_err=metrics(loaded.float()-orig)
        payload_cpu=core._to_cpu(payload)
        payload_cpu["layer"]=layer; payload_cpu["name"]=name
        buffer=io.BytesIO();torch.save(payload_cpu,buffer);serialized_bytes=buffer.tell();buffer.close()
        G=payload["padded_N"]//cfg["K"]
        rec={"idx":idx,"layer":layer,"name":name,"shape":list(w.shape),"seed":kwargs["seed"],"groups":G,
          "patched_groups":int(payload["patch"]["out_idx"].numel()),"patch_ratio":payload["patch_stats"]["patched_ratio"],
          "patch_stats_encoder":payload["patch_stats"],"targets_used":payload["targets_used"],
          "theta_bytes":sum(tb(st["encoded"]) for st in payload["stages"]),
          "patch_bytes":tb(payload["patch"]),"scale_bytes":tb(payload["row_scale"])+tb(payload["col_scale"]),
          "stats_bytes":sum(tb({k:st[k] for k in ["mu","sigma","x0","alpha"]}) for st in payload["stages"]),
          "tensor_payload_bytes":tb(payload),"serialized_payload_bytes":serialized_bytes,
          "stage_codecs":[st["encoded"]["codec"] for st in payload["stages"]],
          "encode_seconds":enc_sec,"decode_seconds":dec_sec,
          "decoded_error":dict(err,rmse=math.sqrt(err["sse"]/err["n"]),mae=err["sae"]/err["n"]),
          "loaded_error":dict(loaded_err,rmse=math.sqrt(loaded_err["sse"]/loaded_err["n"]),mae=loaded_err["sae"]/loaded_err["n"])}
        for k in ["theta_bytes","patch_bytes","scale_bytes","stats_bytes","tensor_payload_bytes","serialized_payload_bytes","groups","patched_groups","encode_seconds","decode_seconds"]: totals[k]+=rec[k]
        totals["n"]+=err["n"];totals["sse"]+=err["sse"];totals["sae"]+=err["sae"];totals["max_abs"]=max(totals["max_abs"],err["max_abs"])
        totals["loaded_sse"]+=loaded_err["sse"];totals["loaded_sae"]+=loaded_err["sae"];totals["loaded_max_abs"]=max(totals["loaded_max_abs"],loaded_err["max_abs"])
        w.copy_(loaded)
        records.append(rec)
        with journal.open("a") as f: f.write(json.dumps(rec,allow_nan=False)+"\n")
        print("MATRIX",idx+1,"/",len(mats),name,"seconds",round(enc_sec,3),"patch",round(rec["patch_ratio"],6),"rmse",rec["decoded_error"]["rmse"],flush=True)
        if (idx+1)%8==0:
            report.update(completed_matrices=idx+1,totals=totals,elapsed_seconds=time.time()-started)
            write_json(out,report)
        del payload,payload_cpu,decoded,orig,err,loaded,loaded_err
        gc.collect()
    tensor=totals["tensor_payload_bytes"];omitted=(total_n-linear_n)*2
    summary={**totals,"linear_payload_ratio":tensor/(linear_n*2),"linear_storage_saving":1-tensor/(linear_n*2),
      "full_tensor_payload_bytes":tensor+omitted,"full_payload_ratio":(tensor+omitted)/(total_n*2),
      "full_storage_saving":1-(tensor+omitted)/(total_n*2),"linear_bits_per_weight":tensor*8/linear_n,
      "full_bits_per_weight":(tensor+omitted)*8/total_n,"global_patch_ratio":totals["patched_groups"]/totals["groups"],
      "global_decoded_rmse":math.sqrt(totals["sse"]/totals["n"]),"global_decoded_mae":totals["sae"]/totals["n"],
      "global_loaded_rmse":math.sqrt(totals["loaded_sse"]/totals["n"]),"global_loaded_mae":totals["loaded_sae"]/totals["n"],
      "unweighted_mean_matrix_patch_ratio":sum(r["patch_ratio"] for r in records)/len(records),
      "unweighted_mean_matrix_rmse":sum(r["decoded_error"]["rmse"] for r in records)/len(records),
      "unweighted_mean_encoder_unpatched_rmse":sum(r["patch_stats_encoder"]["remain_rmse"] for r in records)/len(records),
      "encoder_relaxation_matrix_count":sum(r["patch_stats_encoder"]["relax_steps"]>0 for r in records),
      "decoded_maxabs_exceeding_requested_matrix_count":sum(r["decoded_error"]["max_abs"]>cfg["target_max_abs"] for r in records),
      "encode_mean_seconds":totals["encode_seconds"]/len(records),
      "encode_min_seconds":min(r["encode_seconds"] for r in records),"encode_max_seconds":max(r["encode_seconds"] for r in records),
      "resident_parameter_bytes_after":sum(p.numel()*p.element_size() for p in model.parameters()),
      "cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated()}
    report.update(status="compressed",completed_matrices=len(records),summary=summary,matrices=records,compression_elapsed_seconds=time.time()-started)
    write_json(out,report)
    print("COMPRESSION_COMPLETE",json.dumps(summary),flush=True)
    if not a.no_eval and a.tasks:
        from audit_eval import run_audit_eval
        report["status"]="evaluating";write_json(out,report)
        for task in a.tasks:
            eval_path=ROOT/"results"/(a.run_label+"_eval_"+task+".json")
            print("EVAL_START",task,flush=True)
            try:
                evaluation=run_audit_eval(model,tokenizer,[task],str(eval_path),batch_size=a.batch_size,num_fewshot=0,limit=None,seed=3047)
                if evaluation.get("status")!="completed" or task not in evaluation.get("results",{}):
                    raise RuntimeError("Task did not complete: "+task)
                counts=evaluation.get("n-samples",{}).get(task,{})
                expected=evaluation.get("dataset_metadata",{}).get(task,{}).get("eval_doc_count")
                if counts.get("effective")!=expected or counts.get("original")!=expected:
                    raise RuntimeError("Task sample count mismatch: "+task+" "+str(counts)+" expected "+str(expected))
                print("EVAL_COMPLETE",task,flush=True)
            except Exception as e:
                import traceback
                traceback.print_exc()
                report.setdefault("evaluation_errors",{})[task]=repr(e)
                write_json(out,report)
    if a.truthfulqa_bleu:
        report["status"]="evaluating_truthfulqa_bleu";write_json(out,report)
        tqa_path=ROOT/"results"/(a.run_label+"_eval_truthfulqa_gen.json")
        print("TRUTHFULQA_BLEU_START",str(tqa_path),"full817 seed1234 batch16 log_samples=True",flush=True)
        try:
            report["tqa_evaluation"]=run_and_publish_tqa(RUN,model,tokenizer,report,tqa_path)
            print("TRUTHFULQA_BLEU_COMPLETE",json.dumps(report["tqa_evaluation"]),flush=True)
            write_json(out,report)
        except Exception as e:
            import traceback
            traceback.print_exc()
            report.setdefault("evaluation_errors",{})["truthfulqa_gen"]=repr(e)
            report.setdefault("tqa_evaluation",{}).update(status="failed",error=repr(e))
            write_json(out,report)
    if a.gsm8k_five_shot:
        report["status"]="evaluating_gsm8k_5shot";write_json(out,report)
        extra_path=ROOT/"results"/(a.run_label+"_eval_gsm8k_5shot.json")
        print("GSM8K_FIVE_SHOT_START",str(extra_path),"full1319 seed1234 batch16 log_samples=True",flush=True)
        try:
            report["extra_evaluation"]=run_and_publish_gsm5(RUN,model,tokenizer,report,extra_path)
            print("GSM8K_FIVE_SHOT_COMPLETE",json.dumps(report["extra_evaluation"]),flush=True)
            write_json(out,report)
        except Exception as e:
            import traceback
            traceback.print_exc()
            report.setdefault("evaluation_errors",{})["gsm8k_5shot"]=repr(e)
            report.setdefault("extra_evaluation",{}).update(status="failed",error=repr(e))
            write_json(out,report)
    report.update(status="completed_with_eval_errors" if report.get("evaluation_errors") else "completed",end_unix=time.time(),elapsed_seconds=time.time()-started)
    write_json(out,report)
    print("RUN_COMPLETE",a.run_label,report["status"],flush=True)
    if report.get("evaluation_errors"): raise SystemExit(2)

if __name__=="__main__":
    try:
        main()
    except BaseException as exc:
        if not isinstance(exc,SystemExit) and RUN is not None:
            RUN.fail(exc)  # requires successful exclusive creation and matching instance ID
        raise
