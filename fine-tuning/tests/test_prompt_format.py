#!/usr/bin/env python3
"""Test different prompt formats to fix 0% accuracy issue"""

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained('unsloth/qwen3-30b-a3b', trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    'unsloth/qwen3-30b-a3b',
    load_in_4bit=True,
    device_map='auto',
    trust_remote_code=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Test question
question = "Hoạt động nào sau đây của ngân hàng Trung Ương sẽ làm tăng cơ sở tiền tệ"
choices = [
    "A. Bán ngoại tệ trên thị trường ngoại hối",
    "B. Cho các ngân hàng thương mại vay",
    "C. Hạ tỷ lệ dự trữ bắt buộc đối với các ngân hàng thương mại",
    "D. Tăng lãi suất chiết khấu"
]
correct_answer = "C"

print(f"\n{'='*70}")
print("TEST 1: Original prompt format (from evaluation script)")
print(f"{'='*70}")

messages1 = [
    {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
    {"role": "user", "content": f"""Câu hỏi: {question}
{chr(10).join(choices)}

Đáp án đúng là:"""}
]

prompt1 = tokenizer.apply_chat_template(messages1, tokenize=False, add_generation_prompt=True)
print(f"\nPrompt:\n{prompt1[-200:]}")  # Last 200 chars

inputs1 = tokenizer(prompt1, return_tensors='pt').to('cuda')
outputs1 = model.generate(**inputs1, max_new_tokens=50, do_sample=False)
response1 = tokenizer.decode(outputs1[0][inputs1['input_ids'].shape[1]:], skip_special_tokens=True)

print(f"\nResponse: {response1[:200]}")
print(f"Parsed answer: {response1[0] if response1 else 'EMPTY'}")

print(f"\n{'='*70}")
print("TEST 2: Vietnamese system prompt + explicit instruction")
print(f"{'='*70}")

messages2 = [
    {"role": "system", "content": "Bạn là trợ lý AI giúp trả lời câu hỏi trắc nghiệm. Chỉ trả lời bằng một chữ cái A, B, C hoặc D."},
    {"role": "user", "content": f"""Câu hỏi: {question}
{chr(10).join(choices)}

Trả lời (chỉ ghi chữ cái):"""}
]

prompt2 = tokenizer.apply_chat_template(messages2, tokenize=False, add_generation_prompt=True)
inputs2 = tokenizer(prompt2, return_tensors='pt').to('cuda')
outputs2 = model.generate(**inputs2, max_new_tokens=5, do_sample=False)
response2 = tokenizer.decode(outputs2[0][inputs2['input_ids'].shape[1]:], skip_special_tokens=True)

print(f"\nResponse: {response2}")
print(f"Parsed answer: {response2.strip()[0] if response2.strip() else 'EMPTY'}")

print(f"\n{'='*70}")
print("TEST 3: Few-shot example")
print(f"{'='*70}")

messages3 = [
    {"role": "system", "content": "Bạn là trợ lý AI trả lời câu hỏi trắc nghiệm tiếng Việt."},
    {"role": "user", "content": """Câu hỏi: Thủ đô của Việt Nam là gì?
A. Hà Nội
B. TP Hồ Chí Minh
C. Đà Nẵng
D. Huế

Đáp án:"""},
    {"role": "assistant", "content": "A"},
    {"role": "user", "content": f"""Câu hỏi: {question}
{chr(10).join(choices)}

Đáp án:"""}
]

prompt3 = tokenizer.apply_chat_template(messages3, tokenize=False, add_generation_prompt=True)
inputs3 = tokenizer(prompt3, return_tensors='pt').to('cuda')
outputs3 = model.generate(**inputs3, max_new_tokens=5, do_sample=False)
response3 = tokenizer.decode(outputs3[0][inputs3['input_ids'].shape[1]:], skip_special_tokens=True)

print(f"\nResponse: {response3}")
print(f"Parsed answer: {response3.strip()[0] if response3.strip() else 'EMPTY'}")

print(f"\n{'='*70}")
print(f"Correct answer: {correct_answer}")
print(f"{'='*70}")
