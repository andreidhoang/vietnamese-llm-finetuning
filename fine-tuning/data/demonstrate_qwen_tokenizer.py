#!/usr/bin/env python3
"""
Deep Dive: Qwen Tokenizer on Vietnamese Language
Demonstrates actual tokenization behavior with real examples
"""

from transformers import AutoTokenizer
import json

print("=" * 80)
print("QWEN TOKENIZER DEEP DIVE - VIETNAMESE LANGUAGE")
print("=" * 80)

# Load Qwen tokenizer
print("\nLoading Qwen2.5-7B-Instruct tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

print(f"✅ Tokenizer loaded")
print(f"   Vocabulary size: {len(tokenizer):,} tokens")
print(f"   Model max length: {tokenizer.model_max_length:,} tokens")
print(f"   Special tokens: {len(tokenizer.all_special_tokens)}")

# ============================================================================
# PART 1: BASIC VIETNAMESE TOKENIZATION
# ============================================================================

print("\n" + "=" * 80)
print("PART 1: BASIC VIETNAMESE TOKENIZATION")
print("=" * 80)

examples = [
    # Simple greetings
    "Xin chào",
    "Chào bạn",
    "Tạm biệt",

    # With diacritics
    "Việt Nam",
    "Tiếng Việt",
    "Hà Nội",
    "Sài Gòn",

    # Common phrases
    "Tôi yêu Việt Nam",
    "Cảm ơn bạn rất nhiều",
    "Xin lỗi, tôi không hiểu",

    # More complex
    "Tôi đang học tiếng Việt",
    "Bạn có thể giúp tôi không?",
    "Hôm nay thời tiết đẹp quá",
]

for text in examples:
    # Tokenize
    tokens = tokenizer.encode(text, add_special_tokens=False)
    decoded_tokens = [tokenizer.decode([t]) for t in tokens]

    print(f"\n📝 Text: \"{text}\"")
    print(f"   Tokens: {len(tokens)}")
    print(f"   Token IDs: {tokens}")
    print(f"   Decoded: {decoded_tokens}")

# ============================================================================
# PART 2: DIACRITICS ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("PART 2: VIETNAMESE DIACRITICS HANDLING")
print("=" * 80)

diacritic_examples = [
    # All tones of 'a'
    ("a", "a (no tone)"),
    ("á", "á (sắc)"),
    ("à", "à (huyền)"),
    ("ả", "ả (hỏi)"),
    ("ã", "ã (ngã)"),
    ("ạ", "ạ (nặng)"),

    # Words with different diacritics
    ("ma", "ma (ghost)"),
    ("má", "má (mother)"),
    ("mà", "mà (but)"),
    ("mả", "mả (tomb)"),
    ("mã", "mã (code)"),
    ("mạ", "mạ (rice seedling)"),

    # Complex diacritics
    ("ă", "ă (short a)"),
    ("ắ", "ắ (short a + sắc)"),
    ("ằ", "ằ (short a + huyền)"),
    ("â", "â (circumflex a)"),
    ("ấ", "ấ (circumflex a + sắc)"),
    ("ầ", "ầ (circumflex a + huyền)"),
]

print("\nVietnamese has 6 tones that change word meaning:")
for char, description in diacritic_examples:
    tokens = tokenizer.encode(char, add_special_tokens=False)
    print(f"   '{char}' ({description}): {len(tokens)} token(s) → {tokens}")

# ============================================================================
# PART 3: TOKENIZATION EFFICIENCY COMPARISON
# ============================================================================

print("\n" + "=" * 80)
print("PART 3: TOKENIZATION EFFICIENCY - VIETNAMESE vs ENGLISH")
print("=" * 80)

comparison_texts = [
    ("Hello, how are you?", "Xin chào, bạn khỏe không?"),
    ("Thank you very much!", "Cảm ơn bạn rất nhiều!"),
    ("I love learning languages", "Tôi yêu học ngôn ngữ"),
    ("What is your name?", "Tên bạn là gì?"),
    ("Good morning, have a nice day!", "Chào buổi sáng, chúc bạn một ngày tốt lành!"),
]

print("\nComparing same-meaning phrases:")
for eng, vie in comparison_texts:
    eng_tokens = tokenizer.encode(eng, add_special_tokens=False)
    vie_tokens = tokenizer.encode(vie, add_special_tokens=False)

    ratio = len(vie_tokens) / len(eng_tokens)
    efficiency = "✅ Good" if ratio < 1.5 else "⚠️ Moderate" if ratio < 2.0 else "❌ Poor"

    print(f"\n📊 EN: \"{eng}\"")
    print(f"   Tokens: {len(eng_tokens)} → {eng_tokens}")
    print(f"   VI: \"{vie}\"")
    print(f"   Tokens: {len(vie_tokens)} → {vie_tokens}")
    print(f"   Ratio: {ratio:.2f}x ({efficiency})")

# ============================================================================
# PART 4: REAL DATASET EXAMPLES
# ============================================================================

print("\n" + "=" * 80)
print("PART 4: REAL DATASET EXAMPLES")
print("=" * 80)

dataset_examples = [
    {
        "dataset": "OpenOrca-Viet",
        "text": "Viết một email ngắn để xin nghỉ phép một ngày vì lý do cá nhân."
    },
    {
        "dataset": "Vi-Alpaca",
        "text": "Giải thích sự khác biệt giữa trí tuệ nhân tạo và machine learning."
    },
    {
        "dataset": "Tiki Multiturn",
        "text": "Tôi muốn mua một chiếc laptop để lập trình, ngân sách khoảng 20 triệu."
    },
    {
        "dataset": "5CD Math",
        "text": "Giải phương trình bậc hai: x² - 5x + 6 = 0"
    },
]

for example in dataset_examples:
    text = example["text"]
    tokens = tokenizer.encode(text, add_special_tokens=False)
    decoded = [tokenizer.decode([t]) for t in tokens]

    print(f"\n📚 Dataset: {example['dataset']}")
    print(f"   Text: \"{text}\"")
    print(f"   Character count: {len(text)}")
    print(f"   Token count: {len(tokens)}")
    print(f"   Tokens per char: {len(tokens)/len(text):.2f}")
    print(f"   First 10 tokens: {decoded[:10]}")

# ============================================================================
# PART 5: CHAT TEMPLATE DEMONSTRATION
# ============================================================================

print("\n" + "=" * 80)
print("PART 5: CHAT TEMPLATE WITH VIETNAMESE")
print("=" * 80)

conversation = [
    {"role": "user", "content": "Xin chào! Bạn có thể giúp tôi học tiếng Việt không?"},
    {"role": "assistant", "content": "Chào bạn! Tôi rất vui được giúp bạn học tiếng Việt. Bạn muốn bắt đầu từ đâu?"},
    {"role": "user", "content": "Tôi muốn học cách chào hỏi và giới thiệu bản thân."},
]

print("\nOriginal conversation:")
for msg in conversation:
    print(f"   [{msg['role']}]: {msg['content']}")

# Apply chat template
formatted_text = tokenizer.apply_chat_template(
    conversation,
    tokenize=False,
    add_generation_prompt=False
)

print("\n📋 After applying chat template:")
print(formatted_text)

# Tokenize the formatted text
tokens = tokenizer.encode(formatted_text)
print(f"\n📊 Token statistics:")
print(f"   Total tokens: {len(tokens)}")
print(f"   Characters: {len(formatted_text)}")
print(f"   Tokens per character: {len(tokens)/len(formatted_text):.3f}")

# ============================================================================
# PART 6: EDGE CASES AND CHALLENGES
# ============================================================================

print("\n" + "=" * 80)
print("PART 6: EDGE CASES AND CHALLENGES")
print("=" * 80)

edge_cases = [
    ("Mixed language", "Tôi đang học Python programming"),
    ("Numbers with VN", "Giá 15.000.000đ cho iPhone 15 Pro"),
    ("Special chars", "Email: nguyenvana@gmail.com, SĐT: 0912-345-678"),
    ("Abbreviations", "TP.HCM (Thành phố Hồ Chí Minh)"),
    ("Emoji mix", "Việt Nam 🇻🇳 đẹp lắm! ❤️"),
    ("Long compound", "Đảng Cộng sản Việt Nam"),
    ("Technical term", "Trí tuệ nhân tạo (Artificial Intelligence)"),
]

print("\nHow tokenizer handles special cases:")
for case_type, text in edge_cases:
    tokens = tokenizer.encode(text, add_special_tokens=False)
    decoded = [tokenizer.decode([t]) for t in tokens]

    print(f"\n🔍 {case_type}: \"{text}\"")
    print(f"   Tokens: {len(tokens)}")
    print(f"   Breakdown: {decoded}")

# ============================================================================
# PART 7: SUBWORD ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("PART 7: SUBWORD TOKENIZATION PATTERNS")
print("=" * 80)

subword_examples = [
    "lập trình",           # Programming
    "lập trình viên",      # Programmer
    "lập trình Python",    # Python programming
    "máy tính",            # Computer
    "máy tính xách tay",   # Laptop
]

print("\nHow words are broken into subwords:")
for text in subword_examples:
    tokens = tokenizer.encode(text, add_special_tokens=False)
    decoded = [tokenizer.decode([t]) for t in tokens]

    print(f"\n   \"{text}\"")
    print(f"   → {len(tokens)} tokens: {decoded}")

# ============================================================================
# PART 8: VOCABULARY CHECK
# ============================================================================

print("\n" + "=" * 80)
print("PART 8: VIETNAMESE VOCABULARY IN QWEN")
print("=" * 80)

common_vietnamese_words = [
    "tôi", "bạn", "chúng", "ta", "họ",
    "là", "có", "không", "và", "với",
    "của", "cho", "từ", "này", "đó",
    "người", "năm", "ngày", "thời", "gian",
]

print("\nChecking if common Vietnamese words are in vocabulary:")
in_vocab = 0
for word in common_vietnamese_words:
    tokens = tokenizer.encode(word, add_special_tokens=False)
    is_single = len(tokens) == 1
    status = "✅" if is_single else f"❌ ({len(tokens)} tokens)"
    if is_single:
        in_vocab += 1
    print(f"   {word:10s} → {status}")

print(f"\n📈 Coverage: {in_vocab}/{len(common_vietnamese_words)} common words are single tokens")

# ============================================================================
# PART 9: FINAL STATISTICS
# ============================================================================

print("\n" + "=" * 80)
print("PART 9: OVERALL TOKENIZATION STATISTICS")
print("=" * 80)

# Create a longer Vietnamese text
long_text = """
Việt Nam là một quốc gia nằm ở phía đông của bán đảo Đông Dương thuộc khu vực
Đông Nam Á. Việt Nam có chung đường biên giới trên đất liền với ba nước láng giềng
là Trung Quốc ở phía bắc, Lào và Campuchia ở phía tây. Đất nước có dân số khoảng
100 triệu người, là quốc gia đông dân thứ 15 trên thế giới.
"""

tokens = tokenizer.encode(long_text.strip(), add_special_tokens=False)

print(f"\n📄 Sample text: Historical passage about Vietnam")
print(f"   Characters: {len(long_text.strip())}")
print(f"   Words (space-separated): {len(long_text.strip().split())}")
print(f"   Tokens: {len(tokens)}")
print(f"   Chars per token: {len(long_text.strip())/len(tokens):.2f}")
print(f"   Tokens per word: {len(tokens)/len(long_text.strip().split()):.2f}")

print("\n" + "=" * 80)
print("✅ ANALYSIS COMPLETE")
print("=" * 80)
