import torch
import lm_eval
from lm_eval.models.huggingface import HFLM
from lm_eval.utils import make_table

def run_lm_eval_harness(
    model, 
    tokenizer, 
    tasks, 
    batch_size="auto", 
    limit=None, 
    device="cuda"
):
    """
    Adapter to run evaluation using the official lm-evaluation-harness.
    
    Args:
        model: Loaded HF model (AutoModelForCausalLM).
        tokenizer: Loaded HF tokenizer.
        tasks: List of task names (e.g., ['piqa', 'hellaswag']).
        batch_size: Batch size for evaluation (int or 'auto').
        limit: Max samples per task (None for all).
        device: Device string (e.g., 'cuda').
    """
    print(f"\n[Eval] Starting lm-evaluation-harness for tasks: {tasks}")
    
    # Wrap the pre-loaded model using HFLM
    # lm-evaluation-harness >= 0.4.0 style
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
    )
    
    # Run evaluation
    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=tasks,
        limit=limit,
        # device is handled by the model placement, but HFLM might check it.
        # Since we passed a pre-loaded model, device management is mostly up to us/accelerate.
    )

    # Print results
    if results is not None:
        print("\n" + make_table(results))
        if "results" in results:
            for task, metrics in results["results"].items():
                print(f"Task: {task}")
                for metric, value in metrics.items():
                    print(f"  {metric}: {value}")
    
    return results