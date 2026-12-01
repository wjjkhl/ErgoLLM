import argparse
import torch
import compression_core as core
import eval_adapter
from main import get_lm_eval_tasks  

def main():
    parser = argparse.ArgumentParser("Evaluate Uncompressed (Baseline) Model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the original model")
    parser.add_argument("--tasks", nargs="+", default=["piqa"], help="List of tasks to evaluate")
    parser.add_argument("--batch_size", type=str, default="auto", help="Batch size for evaluation")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit samples for quick testing")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--device_map", type=str, default="cuda", choices=["cuda", "auto"])
    args = parser.parse_args()
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    print(f"Loading baseline model from: {args.model_path}")
    model, tokenizer = core.load_model(
        args.model_path, 
        torch_dtype=dtype_map[args.dtype], 
        device_map=args.device_map
    )
    final_tasks = get_lm_eval_tasks(args.tasks)
    eval_adapter.run_lm_eval_harness(
        model=model, 
        tokenizer=tokenizer, 
        tasks=final_tasks, 
        batch_size=args.batch_size, 
        limit=args.max_samples
    )

if __name__ == "__main__":
    main()