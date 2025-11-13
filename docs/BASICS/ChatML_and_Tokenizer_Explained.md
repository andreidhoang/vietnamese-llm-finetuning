# ChatML Format and Qwen Tokenizer Explained (Vietnamese Examples)

A comprehensive guide explaining ChatML format and tokenization from first principles with Vietnamese language examples.

---

## Table of Contents
1. [What is ChatML Format?](#what-is-chatml-format)
2. [ChatML Structure with Vietnamese Examples](#chatml-structure)
3. [Tokenization Fundamentals](#tokenization-fundamentals)
4. [Padding: Why and How](#padding)
5. [Left vs Right Padding](#left-vs-right-padding)
6. [Qwen-Specific Configuration](#qwen-specific-configuration)
7. [Complete Training Pipeline](#complete-training-pipeline)

---

## What is ChatML Format?

**ChatML (Chat Markup Language)** is a structured format for representing conversations between users and AI assistants. It was designed to clearly separate different "speakers" in a conversation.

### Core Concept

ChatML wraps each message with special tokens to mark:
- **WHO** is speaking (system, user, or assistant)
- **WHERE** the message starts and ends

### Special Tokens

```
<|im_start|>  = "instant message start" - marks beginning of a message
<|im_end|>    = "instant message end" - marks end of a message
```

### Why ChatML?

1. **Clear boundaries** between different speakers
2. **Model learns context** - understands it should respond as "assistant" only
3. **Prevents confusion** in multi-turn conversations
4. **Standardized format** across different models (Qwen, GPT, etc.)

---

## ChatML Structure

### Basic Template

```
<|im_start|>ROLE
CONTENT<|im_end|>
```

Where `ROLE` can be:
- `system` - Sets the AI's behavior/personality
- `user` - The human's message
- `assistant` - The AI's response

### Example 1: Simple Q&A in Vietnamese

**Python representation:**
```python
messages = [
    {
        "role": "system",
        "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    },
    {
        "role": "user",
        "content": "Thủ đô của Việt Nam là gì?"
    },
    {
        "role": "assistant",
        "content": "Thủ đô của Việt Nam là Hà Nội."
    }
]
```

**ChatML format (what the model actually sees):**
```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Thủ đô của Việt Nam là gì?<|im_end|>
<|im_start|>assistant
Thủ đô của Việt Nam là Hà Nội.<|im_end|>
```

### Example 2: Multi-turn Conversation

**ChatML format:**
```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Hôm nay thời tiết thế nào?<|im_end|>
<|im_start|>assistant
Tôi xin lỗi, tôi không thể truy cập thông tin thời tiết thời gian thực. Bạn có thể kiểm tra trên các ứng dụng thời tiết hoặc trang web.<|im_end|>
<|im_start|>user
Vậy làm sao để tôi biết nên mặc gì?<|im_end|>
<|im_start|>assistant
Bạn có thể:
1. Kiểm tra dự báo thời tiết trên điện thoại
2. Nhìn ra ngoài cửa sổ
3. Mặc nhiều lớp để dễ điều chỉnh<|im_end|>
```

### Example 3: Generation Mode

**Training mode** (includes complete response):
```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Giải thích về trí tuệ nhân tạo bằng tiếng Việt đơn giản.<|im_end|>
<|im_start|>assistant
Trí tuệ nhân tạo (AI) là khả năng của máy tính...<|im_end|>
```

**Inference mode** (model will continue from here):
```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Giải thích về trí tuệ nhân tạo bằng tiếng Việt đơn giản.<|im_end|>
<|im_start|>assistant
```
↑ Notice the prompt ends with `<|im_start|>assistant\n` - the model generates from here!

---

## Tokenization Fundamentals

### What is Tokenization?

**Tokenization** converts human-readable text into numbers (token IDs) that neural networks can process.

### The Process

```
Text → Subword Tokens → Token IDs → Model Embeddings
```

**Example with Vietnamese:**

```
Original text:
"Xin chào! Tôi là trợ lý AI thông minh."

↓ Step 1: Split into subword tokens

Tokens: ['Xin', 'Ġchào', '!', 'ĠTôi', 'Ġlà', 'Ġtr', 'ợ', 'Ġlý', 'ĠAI', 'Ġth', 'ông', 'Ġminh', '.']

↓ Step 2: Convert to token IDs

Token IDs: [37326, 15940, 0, 220, 99721, 83268, 97, 1035, 75726, 32850, 18066, 65485, 13]

↓ Step 3: Model processes these numbers

Neural network embeddings...
```

### Vietnamese-Specific Challenges

Vietnamese has special characteristics that affect tokenization:

1. **Diacritics** (dấu):
   - á, à, ả, ã, ạ
   - ă, ắ, ằ, ẳ, ẵ, ặ
   - â, ấ, ầ, ẩ, ẫ, ậ
   - é, è, ẻ, ẽ, ẹ
   - ê, ế, ề, ể, ễ, ệ
   - And more...

2. **Multi-byte UTF-8 characters**:
   - Each diacritic mark may use 2-3 bytes
   - Good tokenizer handles this efficiently

3. **Compound words**:
   - "trí tuệ nhân tạo" (artificial intelligence)
   - Each word is separate but forms a concept

**Qwen's tokenizer handles Vietnamese well** because:
- Large vocabulary (~150K tokens) includes Vietnamese
- Trained on multilingual data
- Preserves diacritics correctly

---

## Padding: Why and How

### Why Do We Need Padding?

Neural networks process data in **batches** for efficiency. Problem: sentences have different lengths!

```
Sentence 1: "Xin chào!"                           → 3 tokens
Sentence 2: "Tôi là trợ lý AI."                  → 7 tokens
Sentence 3: "Việt Nam là một đất nước xinh đẹp." → 12 tokens
```

**Solution:** Add padding tokens to make all sequences the same length.

### How Padding Works

**Without padding (can't batch):**
```
Sentence 1: [37326, 15940, 0]
Sentence 2: [99721, 83268, 97, 1035, 75726]
Sentence 3: [52146, 20824, 83268, 28903, 42896, 48652, 73184, 98765]
            ↑ Different lengths - can't form a tensor!
```

**With padding (can batch):**
```
Sentence 1: [37326, 15940, 0,     <PAD>, <PAD>, <PAD>, <PAD>, <PAD>]
Sentence 2: [99721, 83268, 97,    1035,  75726, <PAD>, <PAD>, <PAD>]
Sentence 3: [52146, 20824, 83268, 28903, 42896, 48652, 73184, 98765]
            ↑ All same length (8) - can form a tensor!
```

### Attention Mask

The **attention mask** tells the model which tokens are real and which are padding:

```
Sentence 1:
  Token IDs:       [37326, 15940, 0,     <PAD>, <PAD>, <PAD>]
  Attention mask:  [1,     1,     1,     0,     0,     0    ]
                    ↑ Real tokens       ↑ Padding (ignore)
```

- `1` = Real token (model should process)
- `0` = Padding token (model should ignore)

---

## Left vs Right Padding

### Right Padding (Training)

Used during **training** because:
- Loss is computed left-to-right
- Model predicts next token sequentially
- Padding at the end doesn't interfere with learning

```
[CONTENT CONTENT CONTENT PAD PAD PAD]
 ↑ Real tokens here      ↑ Padding
```

**Example:**
```
Tokens: ['Xin', 'chào', '!', '<PAD>', '<PAD>', '<PAD>']
         ↑ Model learns from these  ↑ Ignored in loss
```

### Left Padding (Generation)

Used during **inference/generation** because:
- Model generates new tokens from the right
- Next token is always added to the end
- Padding on the left keeps generation position consistent

```
[PAD PAD PAD CONTENT CONTENT CONTENT]
 ↑ Padding  ↑ Real tokens here
```

**Example during generation:**
```
Step 1: [PAD PAD PAD 'Xin' 'chào']
Step 2: [PAD PAD PAD 'Xin' 'chào' '!']
Step 3: [PAD PAD PAD 'Xin' 'chào' '!' 'Tôi']
         ↑ Keeps prompt position stable
```

### Visual Comparison

**Right Padding (Training):**
```
Text: "Xin chào!"
Padded: [Xin][chào][!][PAD][PAD][PAD][PAD]
Loss:    ✓    ✓    ✓   X    X    X    X
```

**Left Padding (Generation):**
```
Text: "Xin chào!"
Padded: [PAD][PAD][PAD][PAD][Xin][chào][!]
Generate:                              → [Tôi]
```

---

## Qwen-Specific Configuration

### Key Settings in Your Training Script

```python
# Tokenizer setup
tokenizer = AutoTokenizer.from_pretrained('unsloth/qwen3-30b-a3b')

# Set pad token to EOS token
tokenizer.pad_token = tokenizer.eos_token  # ID: 151645

# For training: right padding
tokenizer.padding_side = "right"

# For inference: left padding
tokenizer.padding_side = "left"
```

### Why pad_token = eos_token?

Qwen models don't have a dedicated PAD token, so we reuse the EOS (End of Sentence) token:
- **Efficient**: No need for extra vocabulary entry
- **Safe**: Attention mask prevents it from affecting predictions
- **Standard**: Common practice in modern LLMs

### Sequence Length Configuration

```yaml
model:
  max_seq_length: 2048  # Maximum tokens per sequence

data:
  max_seq_length: 2048
  packing: true  # Combines multiple short examples efficiently
```

**What happens to longer sequences?**
- Truncated to 2048 tokens
- Very rare in your dataset (most Vietnamese QA is < 512 tokens)

### ChatML Special Tokens in Qwen

```
<|im_start|> → Token ID: 151644
<|im_end|>   → Token ID: 151645
```

These are **added to the vocabulary** during Qwen's pre-training, so the model understands their special meaning.

---

## Complete Training Pipeline

### End-to-End Example with Vietnamese Data

#### Step 1: Raw Data

```python
qa_pair = {
    "question": "Việt Nam có bao nhiêu tỉnh thành?",
    "answer": "Việt Nam có 63 tỉnh thành, bao gồm 58 tỉnh và 5 thành phố trực thuộc trung ương."
}
```

#### Step 2: Format as ChatML Messages

```python
messages = [
    {
        "role": "system",
        "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    },
    {
        "role": "user",
        "content": "Việt Nam có bao nhiêu tỉnh thành?"
    },
    {
        "role": "assistant",
        "content": "Việt Nam có 63 tỉnh thành, bao gồm 58 tỉnh và 5 thành phố trực thuộc trung ương."
    }
]
```

#### Step 3: Convert to ChatML Format

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Việt Nam có bao nhiêu tỉnh thành?<|im_end|>
<|im_start|>assistant
Việt Nam có 63 tỉnh thành, bao gồm 58 tỉnh và 5 thành phố trực thuộc trung ương.<|im_end|>
```

#### Step 4: Tokenize

```
Token IDs: [151644, 8948, 198, 2610, 525, 78803, 11, 3465, 553, 47700, 15834, 13, ...]
           ↑ <|im_start|>system...

Total tokens: ~87 tokens
```

#### Step 5: Training

```
Input:  [151644, 8948, 198, 2610, 525, 78803, ...]
        ↑ Model sees these tokens

Target: [8948, 198, 2610, 525, 78803, 11, ...]
        ↑ Model predicts these (shifted by 1)

Loss:   Only computed on assistant's response tokens
        (system and user tokens are seen but not included in loss)
```

### What Happens During Training?

1. **Forward pass**: Model predicts next token at each position
2. **Loss calculation**: Compare predictions with actual tokens
3. **Masking**: Only compute loss on assistant's response
4. **Backpropagation**: Update weights to improve predictions
5. **Repeat**: For all 320,570 training examples

### Data Flow Summary

```
Vietnamese Text
    ↓
ChatML Format (structured conversation)
    ↓
Token IDs (numbers)
    ↓
Padded Batches (same length)
    ↓
Model Forward Pass
    ↓
Loss Calculation (only on assistant tokens)
    ↓
Backpropagation (update weights)
    ↓
Better Model! 🎯
```

---

## Key Takeaways

### 1. ChatML Format
- ✅ Structures conversations with `<|im_start|>ROLE` and `<|im_end|>`
- ✅ Separates system, user, and assistant messages
- ✅ Model learns to respond only as assistant

### 2. Tokenization
- ✅ Converts text → numbers (token IDs)
- ✅ Vietnamese handled well by Qwen tokenizer
- ✅ Preserves diacritics and UTF-8 characters

### 3. Padding
- ✅ Makes all sequences same length for batching
- ✅ Right padding for training (loss computed on real tokens)
- ✅ Left padding for generation (keeps position stable)
- ✅ Attention mask tells model what's real vs padding

### 4. Qwen Configuration
- ✅ `pad_token = eos_token` (ID: 151645)
- ✅ `padding_side = "right"` for training
- ✅ `max_seq_length = 2048` tokens
- ✅ ChatML natively supported

### 5. Training Pipeline
```
Raw Vietnamese QA
  → ChatML messages
  → Token IDs
  → Padded batches
  → Model training
  → Fine-tuned Qwen model 🚀
```

---

## Vietnamese-Specific Notes

### Diacritics Are Preserved

✅ **Correct tokenization:**
```
"Tiếng Việt" → ['Ti', 'ếng', 'ĠViệt']
```

❌ **Bad tokenization (some models):**
```
"Tiếng Việt" → ['Ti', 'e', '&#769;', 'ng', 'Vi', 'e', '&#803;', 't']
                 ↑ Breaks diacritics into combining characters
```

Qwen handles Vietnamese correctly! 🎉

### Common Vietnamese Tokens

The tokenizer efficiently handles:
- Common words: "là", "của", "được", "có", "và"
- Particles: "đã", "sẽ", "đang"
- Pronouns: "tôi", "bạn", "chúng ta"
- Question words: "gì", "nào", "như thế nào"

### Typical Token Counts

| Vietnamese Text Length | Approximate Tokens |
|------------------------|-------------------|
| Short answer (1 sentence) | 10-20 tokens |
| Medium answer (paragraph) | 50-150 tokens |
| Long answer (multiple paragraphs) | 200-500 tokens |
| Your max_seq_length | 2048 tokens |

Most of your training data fits comfortably within the 2048 limit! ✅

---

## Appendix: Quick Reference

### ChatML Structure
```
<|im_start|>system
{system_message}<|im_end|>
<|im_start|>user
{user_message}<|im_end|>
<|im_start|>assistant
{assistant_response}<|im_end|>
```

### Token IDs Reference
```
<|im_start|>     → 151644
<|im_end|>       → 151645
PAD (= EOS)      → 151645
```

### Padding Side
```
Training:   padding_side = "right"  [CONTENT PAD PAD]
Generation: padding_side = "left"   [PAD PAD CONTENT]
```

### Your Training Config
```
Model: unsloth/qwen3-30b-a3b
Max sequence: 2048 tokens
Training samples: 320,570
Format: ChatML
Language: Vietnamese
```

---

**End of Document** 📚
