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
    print(f"\n[Eval] Starting lm-evaluation-harness for tasks: {tasks}")
    
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
    )
    
    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=tasks,
        limit=limit,
    )

    if results is not None:
        print("\n" + make_table(results))
        if "results" in results:
            for task, metrics in results["results"].items():
                print(f"Task: {task}")
                for metric, value in metrics.items():
                    print(f"  {metric}: {value}")
    
    return results