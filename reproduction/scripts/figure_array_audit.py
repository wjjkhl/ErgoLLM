#!/usr/bin/env python3
from pathlib import Path
import json, hashlib, time
import torch, numpy as np
from safetensors import safe_open
from release_paths import checkpoint_path, checkpoint_shard
ROOT=Path(__file__).resolve().parents[1]
(ROOT/"results").mkdir(parents=True, exist_ok=True)
MODEL=Path(checkpoint_path("llama3"))
torch.set_num_threads(4)
index=json.loads((MODEL/"model.safetensors.index.json").read_text())["weight_map"]
out={"model_path":str(MODEL),"dtype":"checkpoint BF16 converted to FP32 for norms","layers":[],"notes":["The submitted anisotropy figure omits a layer index; all 32 down projections are checked.","This verifies numerical norm arrays and top column positions, not an unidentified plotting script."]}
arrays={}
for layer in range(32):
    key=f"model.layers.{layer}.mlp.down_proj.weight"
    with safe_open(MODEL/index[key],framework="pt",device="cpu") as f: raw=f.get_tensor(key)
    digest=hashlib.sha256(raw.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    w=raw.float();row=torch.linalg.vector_norm(w,dim=1);col=torch.linalg.vector_norm(w,dim=0)
    ss=float((w.double()**2).sum().item())
    vals,ids=torch.topk(col,10)
    r={"layer_index_zero_based":layer,"tensor_key":key,"shape":list(w.shape),"tensor_sha256":digest,
       "row_min":float(row.min()),"row_max":float(row.max()),"row_mean":float(row.mean()),
       "column_min":float(col.min()),"column_max":float(col.max()),"column_mean":float(col.mean()),
       "column_argmax":int(col.argmax()),"column11579_norm":float(col[11579]),
       "top10_columns":ids.tolist(),"top10_column_norms":vals.tolist(),
       "frobenius_squared":ss,"row_norms_squared_sum":float((row.double()**2).sum()),
       "column_norms_squared_sum":float((col.double()**2).sum())}
    out["layers"].append(r);arrays[f"layer{layer}_rows"]=row.numpy();arrays[f"layer{layer}_cols"]=col.numpy()
    (ROOT/"results/figure_anisotropy_audit.json").write_text(json.dumps(out,indent=2))
    print("LAYER",layer,"argmax",r["column_argmax"],"row_max",r["row_max"],"col_max",r["column_max"],flush=True)
    del raw,w,row,col
out["max_column_matches_11579"]=[r["layer_index_zero_based"] for r in out["layers"] if r["column_argmax"]==11579]
out["status"]="completed"
(ROOT/"results/figure_anisotropy_audit.json").write_text(json.dumps(out,indent=2))
np.savez_compressed(ROOT/"results/figure_anisotropy_arrays.npz",**arrays)
print("COMPLETED",out["max_column_matches_11579"],flush=True)
