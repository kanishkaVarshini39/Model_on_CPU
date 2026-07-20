import time
import os
from pathlib import Path
import onnxruntime as ort
from transformers import AutoTokenizer
from optimum.onnxruntime import ORTModelForCausalLM


session_options = ort.SessionOptions()


# Thread Spinning: Prevent threads from going to sleep between layer computations
session_options.add_session_config_entry("session.intra_op.allow_spinning", "1")

# Optional: Force system allocator optimizations if operating on Linux/macOS systems
# os.environ["OMP_NUM_THREADS"] = str(PHYSICAL_CORES)

# ---------------------------------------------------------
# 2. Load Tokenizer & Quantized Model
# ---------------------------------------------------------
model_dir = Path("qwen-onnx-int8")

print("Loading optimized INT4 model into CPU engine...")
start_time = time.time()

tokenizer = AutoTokenizer.from_pretrained(model_dir)

model = ORTModelForCausalLM.from_pretrained(
    model_dir,
    provider="CPUExecutionProvider",
    use_cache=True,                  # Explicit stateful KV-Cache routing
    session_options=session_options   # Injects the low-latency thread constraints
)

print(f"Model initialized in {time.time() - start_time:.2f} seconds!")

# ---------------------------------------------------------
# 3. Text Generation Engine
# ---------------------------------------------------------
def generate_response(prompt: str, max_new_tokens: int = 512):
    # Format the prompt structure safely via Qwen templates
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    model_inputs = tokenizer([text], return_tensors="pt")
    
    print("\nGenerating response...", end="", flush=True)
    inference_start = time.time()
    
    # Accelerated execution signature
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        
        # SPEED TRICK: Turn off random sampling to eliminate heavy array-sorting 
        # operations across Qwen's large 151k vocabulary map on every token step.
        do_sample=False, 
        
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id
    )
    
    # Isolate newly generated token ids
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    elapsed_time = time.time() - inference_start
    
    return response, elapsed_time

# ---------------------------------------------------------
# 4. Interactive Execution Loop
# ---------------------------------------------------------
if __name__ == "__main__":
    print("\n--- Optimized Qwen 2.5 1.5B INT4 CPU Session Active ---")
    print("Type 'exit' to terminate.\n")
    
    while True:
        user_query = input("User: ")
        if user_query.strip().lower() == 'exit':
            break
            
        if not user_query.strip():
            continue
            
        try:
            reply, duration = generate_response(user_query)
            print(f"\rAssistant: {reply}")
            print(f"\n[Inference completed in {duration:.2f} seconds]")
            print("-" * 50)
        except Exception as e:
            print(f"\nAn error occurred during inference: {e}\n")