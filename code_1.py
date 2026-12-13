from transformers import pipeline

# Option A: Small causal instruction model (set return_full_text=False for clean answers)
gen_pipe = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-0.5B-Instruct",
    device_map="auto",
    return_full_text=False,
)

# Option B: Lightweight seq2seq model
# gen_pipe = pipeline("text2text-generation", model="google/flan-t5-base", device_map="auto")

answer = generate_with_hf_model(prompt, generator_pipeline=gen_pipe, max_new_tokens=260)
print(answer)