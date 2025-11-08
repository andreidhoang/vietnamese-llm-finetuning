#!/usr/bin/env python3
"""
Show the difference between old (raw) and new (ChatML) prompt formats
This helps visualize why the changes were necessary
"""

from transformers import AutoTokenizer

# Sample VMLU question
sample_question = {
    'question': 'Thủ đô của Việt Nam là gì?',
    'option_a': 'Hà Nội',
    'option_b': 'Hồ Chí Minh',
    'option_c': 'Đà Nẵng',
    'option_d': 'Cần Thơ',
    'answer': 'A'
}

def format_raw(example):
    """OLD format (before changes)"""
    return f"""Câu hỏi: {example['question']}
A. {example['option_a']}
B. {example['option_b']}
C. {example['option_c']}
D. {example['option_d']}

Đáp án đúng là:"""

def format_chatml(example, tokenizer):
    """NEW format (after changes) - matches training"""
    base_prompt = f"""Câu hỏi: {example['question']}
A. {example['option_a']}
B. {example['option_b']}
C. {example['option_c']}
D. {example['option_d']}

Đáp án đúng là:"""
    
    messages = [
        {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
        {"role": "user", "content": base_prompt}
    ]
    
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

def main():
    print("="*80)
    print("VMLU PROMPT FORMAT COMPARISON")
    print("="*80)
    print()
    
    # Show raw format
    print("📝 OLD FORMAT (Before Changes)")
    print("-"*80)
    raw_prompt = format_raw(sample_question)
    print(raw_prompt)
    print("-"*80)
    print()
    
    # Load tokenizer to demonstrate ChatML format
    print("Loading tokenizer to show ChatML format...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-30B-A3B-Instruct",
            trust_remote_code=True
        )
        
        # Show ChatML format
        print()
        print("✅ NEW FORMAT (After Changes) - Matches Training!")
        print("-"*80)
        chatml_prompt = format_chatml(sample_question, tokenizer)
        print(chatml_prompt)
        print("-"*80)
        print()
        
        # Show the difference
        print("🔍 KEY DIFFERENCES")
        print("="*80)
        print("1. ✅ System prompt added: 'You are Qwen, created by Alibaba Cloud...'")
        print("2. ✅ Proper chat markers: <|im_start|> and <|im_end|>")
        print("3. ✅ Role-based formatting: system → user → assistant")
        print("4. ✅ Generation prompt: <|im_start|>assistant\\n")
        print()
        print("WHY THIS MATTERS:")
        print("-"*80)
        print("• Training script uses ChatML format (see train_qwen3_vietnamese_improved.py)")
        print("• Evaluation MUST use same format for fair comparison")
        print("• Old format → Model doesn't recognize as instruction")
        print("• New format → Model performs as trained")
        print()
        print("IMPACT ON RESULTS:")
        print("-"*80)
        print("• Old format: May get lower accuracy (format mismatch)")
        print("• New format: True model performance (format match)")
        print("• Difference: Can be 5-10% accuracy points!")
        print()
        print("✅ Changes implemented: evaluate_vmlu.py now uses ChatML by default")
        print("="*80)
        
    except Exception as e:
        print(f"⚠️  Could not load tokenizer: {e}")
        print()
        print("This is okay - the script will work when you run evaluation.")
        print("This demo script just shows the format difference.")
        print()
        print("Key takeaway: New format uses ChatML tags like:")
        print("  <|im_start|>system")
        print("  <|im_start|>user")
        print("  <|im_start|>assistant")
        print()
        print("This matches exactly what the model sees during training!")

if __name__ == "__main__":
    main()

