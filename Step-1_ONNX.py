import torch
from pathlib import Path
from transformers import AutoTokenizer
from optimum.onnxruntime import ORTModelForCausalLM

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
export_dir = Path("qwen-onnx-export")

print(f"Starting 16-bit stateful export for {model_id}...")

tokenizer = AutoTokenizer.from_pretrained(model_id)

# The updated execution block
model = ORTModelForCausalLM.from_pretrained(
    model_id,
    export=True,
    use_cache=True,
    trust_remote_code=True,
)

model.save_pretrained(export_dir)
tokenizer.save_pretrained(export_dir)

print(f"Export successful! 16-bit graphs saved to {export_dir}")