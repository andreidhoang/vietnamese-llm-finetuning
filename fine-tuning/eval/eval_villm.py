#!/usr/bin/env python3
"""
ViLLM-Eval Evaluation Script
Evaluates Vietnamese LLM on multiple tasks using lm-evaluation-harness
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime

def load_config():
    """Load model configuration"""
    config_path = Path(__file__).parent.parent / "configs" / "model_config.json"
    with open(config_path, 'r') as f:
        return json.load(f)

def run_villm_eval(config):
    """Run ViLLM-Eval evaluation using lm-evaluation-harness"""

    print("=" * 80)
    print("ViLLM-Eval: Vietnamese LLM Evaluation")
    print("=" * 80)
    print(f"Model: {config['model_name']}")
    print(f"Checkpoint: {config['checkpoint']}")
    print(f"Adapter: {config['adapter_path']}")
    print()

    # Change to ViLLM-Eval directory
    villm_path = config['datasets']['villm_eval']
    os.chdir(villm_path)

    # Install if not already installed
    print("Installing lm-evaluation-harness...")
    os.system("pip install -q -e . 2>&1 | grep -v 'Requirement already satisfied' | head -10")

    # Prepare output directory
    output_dir = config['output_dir']
    os.makedirs(output_dir, exist_ok=True)
    output_file = f"{output_dir}/villm_eval_results.json"

    # Construct evaluation command
    # For LoRA models, we need to use peft support
    model_args = f"pretrained={config['base_model']},peft={config['adapter_path']},dtype=bfloat16"

    # List available Vietnamese tasks first
    print("\nChecking available Vietnamese tasks...")
    os.system("lm_eval --tasks list | grep -i viet | head -20")

    # Run evaluation on key Vietnamese tasks
    # Using tasks that are actually available in lm-evaluation-harness
    tasks = "arc_vi_challenge,arc_vi_easy,vmlu,xcopa_vi,xnli_vi,truthfulqa_vi_mc1,truthfulqa_vi_mc2"

    cmd = f"""lm_eval --model hf \\
        --model_args {model_args} \\
        --tasks {tasks} \\
        --device {config['device']} \\
        --batch_size {config['evaluation_settings']['batch_size']} \\
        --output_path {output_dir} \\
        --log_samples \\
        2>&1 | tee {output_dir}/villm_eval.log"""

    print(f"\nRunning evaluation command:")
    print(cmd)
    print("\nThis may take 2-3 hours...")
    print()

    # Run the command
    exit_code = os.system(cmd)

    if exit_code == 0:
        print(f"\n✓ ViLLM-Eval completed successfully!")
        print(f"Results saved to: {output_file}")

        # Parse and format results
        try:
            results_file = Path(output_dir) / "results.json"
            if results_file.exists():
                with open(results_file, 'r') as f:
                    results = json.load(f)

                # Create formatted output
                formatted_results = {
                    "evaluation": "ViLLM-Eval",
                    "model": config['model_name'],
                    "checkpoint": config['checkpoint'],
                    "timestamp": datetime.now().isoformat(),
                    "tasks": results.get("results", {}),
                    "config": results.get("config", {})
                }

                with open(output_file, 'w') as f:
                    json.dump(formatted_results, f, indent=2, ensure_ascii=False)

                print(f"\nFormatted results saved to: {output_file}")

                # Print summary
                print("\n" + "=" * 80)
                print("RESULTS SUMMARY")
                print("=" * 80)
                for task, metrics in formatted_results["tasks"].items():
                    print(f"\n{task}:")
                    for metric, value in metrics.items():
                        if isinstance(value, (int, float)):
                            print(f"  {metric}: {value:.4f}")

                return formatted_results
            else:
                print(f"Warning: results.json not found")
                return {"error": "results.json not found"}
        except Exception as e:
            print(f"Warning: Could not parse results: {e}")
            return {"error": str(e)}
    else:
        print(f"\n✗ ViLLM-Eval failed with exit code {exit_code}")
        return {"error": f"Evaluation failed with exit code {exit_code}"}

def main():
    """Main execution"""
    config = load_config()
    results = run_villm_eval(config)

    if "error" not in results:
        print("\n✓ ViLLM-Eval evaluation completed successfully!")
        return 0
    else:
        print(f"\n✗ ViLLM-Eval evaluation failed: {results['error']}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
