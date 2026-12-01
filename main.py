import os
import argparse
import torch
import compression_core as core  # Import the unchanged logic
import eval_adapter              # Import the new evaluation logic

# ============================================================
# Main: run Size profile (A) + Quality profile (B)
# ============================================================
def build_profile_cfg(profile: str, args):
    if profile == "size":
        # A: guarantee compression (small patch cap, 2-stage)
        return dict(
            K=args.K,
            U=args.U,
            B=args.B,
            eps_list=[args.eps1, args.eps2],
            refine_list=[args.refine_R1, args.refine_R2],
            seed=args.seed,
            group_subchunk=args.group_subchunk,
            target_max_abs=args.target_max_abs,
            target_mean_abs=args.target_mean_abs,
            target_rmse=args.target_rmse,
            max_patch_ratio=args.max_patch_ratio_size,
            scale_mode=args.scale_mode_size,
            scale_iters=args.scale_iters,
            scale_eps=args.scale_eps,
        )
    elif profile == "quality":
        # B: higher fidelity under compression (3-stage + rowcol scaling + larger patch cap)
        eps_list = [args.eps1_q, args.eps2_q, args.eps3_q] if args.use_3stage else [args.eps1_q, args.eps2_q]
        refine_list = [args.refine_R1_q, args.refine_R2_q, args.refine_R3_q] if args.use_3stage else [args.refine_R1_q, args.refine_R2_q]
        return dict(
            K=args.K,
            U=args.U_q,
            B=args.B_q,
            eps_list=eps_list,
            refine_list=refine_list,
            seed=args.seed,
            group_subchunk=args.group_subchunk,
            target_max_abs=args.target_max_abs_q,
            target_mean_abs=args.target_mean_abs_q,
            target_rmse=args.target_rmse_q,
            max_patch_ratio=args.max_patch_ratio_quality,
            scale_mode=args.scale_mode_quality,
            scale_iters=args.scale_iters,
            scale_eps=args.scale_eps,
        )
    else:
        raise ValueError(profile)

def get_lm_eval_tasks(task_args):
    """
    Map short names to lm_eval task names.
    Supported: Wiki, LMB, PIQA, Hella, Wino, ARC-e, ARC-c, BoolQ, OBQA, SciQ, MathQA, TruthfulQA, GSM8K
    """
    mapping = {
        "wiki": "wikitext",
        "lmb": "lambada_openai",
        "piqa": "piqa",
        "hella": "hellaswag",
        "hellas": "hellaswag",  # alias
        "wino": "winogrande",
        "winog": "winogrande",  # alias
        "arc-e": "arc_easy",
        "arc_e": "arc_easy",    # alias
        "arc-c": "arc_challenge",
        "boolq": "boolq",
        "obqa": "openbookqa",
        "openb": "openbookqa",  # alias
        "sciq": "sciq",
        "mathqa": "mathqa",
        "truthfulqa": "truthfulqa_mc2", # default to MC2 for accuracy
        "gsm8k": "gsm8k"
    }
    
    final_tasks = []
    if not task_args:
        return ["piqa"] # default
        
    for t in task_args:
        t_lower = t.lower()
        if t_lower in mapping:
            final_tasks.append(mapping[t_lower])
        else:
            # Assume user provided a valid lm_eval task name directly
            final_tasks.append(t)
    return final_tasks

def main():
    parser = argparse.ArgumentParser("LLAMA/OPT Dual-Profile Ergodic Compression (A=size, B=quality)")

    parser.add_argument("--run", type=str, default="both", choices=["size", "quality", "both"])
    parser.add_argument("--model_path", type=str, required=True, help="Path to Llama-3-8B, Llama-2-7B, or OPT-6.7B")
    parser.add_argument("--after_dir", type=str, default="./compressed_output")

    # Replaces old data_path/label_path args
    parser.add_argument("--tasks", nargs="+", default=["piqa"], 
                        help="List of tasks to evaluate (e.g., piqa hella openb arc-e mathqa truthfulqa gsm8k)")
    parser.add_argument("--eval_batch_size", type=str, default="1", 
                        help="Batch size for evaluation. Use 'auto' or an integer.")
    
    parser.add_argument("--max_samples", type=int, default=None, help="Limit samples for quick testing")
    parser.add_argument("--verbose", action="store_true")

    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--device_map", type=str, default="cuda", choices=["cuda", "auto"])
    parser.add_argument("--overwrite", action="store_true")

    # shared
    parser.add_argument("--K", type=int, default=8)
    parser.add_argument("--seed", type=int, default=3047)
    parser.add_argument("--group_subchunk", type=int, default=8192)

    # scaling
    parser.add_argument("--scale_iters", type=int, default=1)
    parser.add_argument("--scale_eps", type=float, default=1e-6)
    parser.add_argument("--scale_mode_size", type=str, default="row", choices=["rowcol", "row", "none"])
    parser.add_argument("--scale_mode_quality", type=str, default="rowcol", choices=["rowcol", "row", "none"])

    # Size profile (A)
    parser.add_argument("--U", type=int, default=16384)
    parser.add_argument("--B", type=int, default=4096)
    parser.add_argument("--eps1", type=float, default=0.18)
    parser.add_argument("--eps2", type=float, default=0.10)
    parser.add_argument("--refine_R1", type=int, default=64)
    parser.add_argument("--refine_R2", type=int, default=64)
    parser.add_argument("--target_max_abs", type=float, default=0.02)
    parser.add_argument("--target_mean_abs", type=float, default=2e-3)
    parser.add_argument("--target_rmse", type=float, default=5e-3)
    parser.add_argument("--max_patch_ratio_size", type=float, default=0.05)

    # Quality profile (B)
    parser.add_argument("--U_q", type=int, default=16384)
    parser.add_argument("--B_q", type=int, default=4096)
    parser.add_argument("--use_3stage", action="store_true")
    parser.add_argument("--eps1_q", type=float, default=0.15)
    parser.add_argument("--eps2_q", type=float, default=0.08)
    parser.add_argument("--eps3_q", type=float, default=0.05)
    parser.add_argument("--refine_R1_q", type=int, default=64)
    parser.add_argument("--refine_R2_q", type=int, default=64)
    parser.add_argument("--refine_R3_q", type=int, default=64)
    parser.add_argument("--target_max_abs_q", type=float, default=0.004)
    parser.add_argument("--target_mean_abs_q", type=float, default=5e-4)
    parser.add_argument("--target_rmse_q", type=float, default=8e-4)
    parser.add_argument("--max_patch_ratio_quality", type=float, default=0.15)

    # Eval only
    parser.add_argument("--eval_only_from", type=str, default=None, 
                        help="Path to a directory containing manifest.json to decode and evaluate (skips compression).")

    args = parser.parse_args()

    # Load Model
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    
    print("\n" + "=" * 80)
    print("Configuration")
    print(f"Model path: {args.model_path}")
    if args.eval_only_from:
        print(f"MODE: EVAL ONLY from {args.eval_only_from}")
    else:
        print(f"MODE: Compression Run ({args.run}) -> {args.after_dir}")
    print("=" * 80)

    # Use function from core module
    model, tokenizer = core.load_model(args.model_path, torch_dtype=torch_dtype, device_map=args.device_map)

    # Resolve evaluation tasks
    eval_tasks = get_lm_eval_tasks(args.tasks)
    eval_batch_size = int(args.eval_batch_size) if args.eval_batch_size.isdigit() else "auto"

    # ==========================================
    # Branch 1: Eval Only
    # ==========================================
    if args.eval_only_from is not None:
        target_dir = args.eval_only_from
        if not os.path.exists(target_dir):
            raise FileNotFoundError(f"Directory not found: {target_dir}")
        
        # Decode using core module
        core.decode_all_from_dir_and_load(model, target_dir)
        
        # Run LM Evaluation Harness
        eval_adapter.run_lm_eval_harness(
            model=model, 
            tokenizer=tokenizer, 
            tasks=eval_tasks, 
            batch_size=eval_batch_size,
            limit=args.max_samples
        )
        return

    # ==========================================
    # Branch 2: Compression Flow
    # ==========================================
    if args.run in ["size", "both"]:
        out_dir_size = os.path.join(args.after_dir, "size")
        cfg_size = build_profile_cfg("size", args)
        core.compress_all_and_save(model, out_dir_size, cfg_size, allow_overwrite=args.overwrite)

    if args.run in ["quality", "both"]:
        out_dir_q = os.path.join(args.after_dir, "quality")
        cfg_q = build_profile_cfg("quality", args)
        core.compress_all_and_save(model, out_dir_q, cfg_q, allow_overwrite=args.overwrite)

        # decode quality model and evaluate
        core.decode_all_from_dir_and_load(model, out_dir_q)
        
        # Run LM Evaluation Harness
        eval_adapter.run_lm_eval_harness(
            model=model, 
            tokenizer=tokenizer, 
            tasks=eval_tasks, 
            batch_size=eval_batch_size,
            limit=args.max_samples
        )

if __name__ == "__main__":
    main()