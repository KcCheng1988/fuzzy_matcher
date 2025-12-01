# Fuzzy Matching with Fine-tuned Small Language Models

## Design Document

**Purpose**: Build a Python package that uses a fine-tuned small language model to perform fuzzy matching between golden answers and production model outputs in entity extraction tasks.

**Date**: December 1, 2025
**Last Updated**: December 1, 2025 (Professional Review Incorporated)

---

## Table of Contents

1. [Problem Analysis](#1-problem-analysis)
2. [Model Selection Strategy](#2-model-selection-strategy)
3. [Training Data Strategy](#3-training-data-strategy)
4. [LLM-Powered Synthetic Data Generation](#4-llm-powered-synthetic-data-generation)
5. [Model Architecture](#5-model-architecture)
6. [Normalization & Pre-processing](#6-normalization--pre-processing)
7. [Inference Optimization Strategy](#7-inference-optimization-strategy)
8. [Package Architecture](#8-package-architecture)
9. [API Design](#9-api-design)
10. [Evaluation Strategy](#10-evaluation-strategy)
11. [Security & Privacy](#11-security--privacy)
12. [Operational Monitoring](#12-operational-monitoring)
13. [Failure Modes & Limitations](#13-failure-modes--limitations)
14. [Implementation Roadmap](#14-implementation-roadmap)
15. [Open Questions & Next Steps](#15-open-questions--next-steps)

---

## 1. Problem Analysis

### 1.1 Core Challenge

Determine if two text values are **semantically equivalent** for entity extraction validation, even when they differ in surface form.

### 1.2 Example Scenarios

| Field Type | Value A | Value B | Should Match? |
|------------|---------|---------|---------------|
| Name | John Smith | Smith, John | ✅ Yes |
| Name | John Smith | Jon Smith | ❌ No (different person) |
| Address | 123 Main St, Apt 5 | Apt 5, 123 Main Street | ✅ Yes |
| Address | 123 Main St | 125 Main St | ❌ No (different location) |
| Date | 01/15/2024 | January 15, 2024 | ✅ Yes |
| Number | 1,000,000 | 1M | ✅ Yes |

### 1.3 Key Insight

There is no need to use a small language model if values are **perfectly identical**. The model is only needed when values **look different but may be semantically the same**.

### 1.4 Why Small Language Models (SLMs) are Ideal

- **Fast inference**: Critical for production validation at scale
- **Low cost**: Compared to large LLM API calls
- **Fine-tunable**: Can learn domain-specific patterns
- **Deterministic**: Consistent results unlike prompt-based LLMs
- **Deployable**: Can run on-premise or edge devices

---

## 2. Model Selection Strategy

### 2.1 Recommended Base Models

| Model | Parameters | Pros | Cons | Recommendation |
|-------|------------|------|------|----------------|
| **MiniLM-L6** | 22M | Extremely fast (~2-3ms) | Lower accuracy ceiling | **Primary choice** |
| **DeBERTa-v3-small** | 44M | Better accuracy | Slower (~8-12ms) | Use if accuracy critical |
| **BERT-tiny** | 11M | Ultra-low latency | Limited capacity | Edge deployment only |
| **DistilBERT** | 66M | Well-supported | Middle ground | Alternative |

### 2.2 Selection Decision Tree

```
Need <5ms latency? → Yes → MiniLM-L6 or BERT-tiny
                   → No → Need >96% accuracy? → Yes → DeBERTa-v3-small
                                                → No → MiniLM-L6
```

### 2.3 Critical: Validate Latency Early

**MUST DO**: Benchmark all models with actual tokenization + inference in your environment before committing. Paper claims ≠ production reality.

**Fallback Plan**: If DeBERTa misses latency targets, immediately switch to MiniLM-L6 + dual-encoder caching strategy.

---

## 3. Training Data Strategy

### 3.1 Data Generation Approaches

| Approach | Pros | Cons |
|----------|------|------|
| **Rule-based generation** | Fast, deterministic, cheap | Limited diversity, misses edge cases |
| **LLM-generated data** | Natural variations, captures edge cases | Cost, requires quality filtering |
| **Hybrid (Recommended)** | Best of both worlds | More complex pipeline |

### 3.2 Types of Training Samples

#### Positive Samples (Matching Pairs)

These are pairs where both values refer to the **same entity**.

**Name Transformations:**
- Case variations: "John Smith" → "JOHN SMITH", "john smith"
- Order swap: "John Smith" → "Smith, John", "Smith John"
- Title additions: "John Smith" → "Mr. John Smith", "Dr. Smith, John"
- Abbreviations: "Robert Smith" → "Rob Smith", "R. Smith"
- Middle name: "John A. Smith" → "John Smith", "John Adam Smith"

**Address Transformations:**
- Abbreviations: "Street" → "St.", "Avenue" → "Ave."
- Order variations: "123 Main St, Apt 5, NYC" → "Apt 5, 123 Main Street, New York City"
- Omissions: "Empire State Building, 350 5th Ave" → "350 5th Avenue"
- Formatting: "New York, NY 10001" → "New York NY, 10001"

**Date Transformations:**
- Format changes: "2024-01-15" → "01/15/2024" → "January 15, 2024"
- With/without timezone information

**Number Transformations:**
- Formatting: "1000000" → "1,000,000" → "1M"
- Currency: "$1,000" → "1000 USD" → "1000 dollars"

#### Negative Samples (Non-Matching Pairs)

**Hard Negatives (Critical for model quality):**
- Similar but different names: "John Smith" vs "John Smyth", "Jon Smith"
- Adjacent addresses: "123 Main St" vs "125 Main St"
- Close dates: "01/15/2024" vs "01/16/2024"
- Typo-like differences that change meaning: "1000" vs "10000"
- Different people same surname: "John Smith" vs "Jane Smith"
- Senior vs Junior: "Robert Smith Jr." vs "Robert Smith Sr."

**Easy Negatives:**
- Completely different values: "John Smith" vs "123 Main Street"
- Different entity types: Name vs Address vs Date

### 3.3 UPDATED Dataset Composition (Includes AMBIGUOUS class)

| Category | Match | No Match | **Ambiguous** | Hard Neg | Easy Neg |
|----------|-------|----------|---------------|----------|----------|
| Names | 12,000 | 5,000 | **2,000** | 3,000 | 1,000 |
| Addresses | 12,000 | 5,000 | **1,500** | 3,000 | 1,000 |
| Dates | 6,000 | 2,500 | **500** | 1,500 | 500 |
| Numbers | 6,000 | 2,500 | **500** | 1,500 | 500 |
| Mixed | 6,000 | 3,000 | **1,000** | 2,000 | 1,000 |
| **Total** | **42,000** | **18,000** | **5,500** | **11,000** | **4,000** |

**NEW**: AMBIGUOUS class for borderline cases (e.g., "Robert Smith" vs "Robert Smith Jr." - could be same person or not). System flags these for human review.

**Ratios**: 52% match, 22% no-match, 7% ambiguous, 14% hard neg, 5% easy neg

**Why more data?**: 60K was insufficient for rare edge cases. 100K+ provides better generalization with international names, uncommon formats.

### 3.4 Data Sources & Quality Gates

1. **Synthetic generation**: Faker library, LLM-generated
2. **Public datasets**: US Census names, OpenAddresses, international name datasets
3. **Production logs**: Real extraction outputs (anonymized, PII-scrubbed)
4. **Manual annotation**: **MANDATORY** for validation/test sets (min 500 samples)

### 3.5 Critical: Phased Data Generation with Gates

**DO NOT** generate all 100K pairs upfront. Use gated approach:

1. **Pilot (1K pairs)**: Generate + manually validate ALL → Measure LLM-judge accuracy
2. **Gate**: If judge accuracy <90%, fix prompts before continuing
3. **Phase 1 (10K pairs)**: Train initial model → Check if performance acceptable
4. **Gate**: If F1 <85%, revisit data strategy
5. **Phase 2 (50K+ pairs)**: Scale up only after validating approach

**Cost Reality**: Budget 2-3x initial estimates for retries, filtering, human review. Add $200-400 for manual validation work.

---

## 4. LLM-Powered Synthetic Data Generation

### 4.1 Why LLM-Generated Data is Superior

LLMs understand the **semantic nuances** that make two values "the same" or "different" in ways that are hard to encode as rules. They can generate:

- Natural variations humans would actually write
- Cultural variations (international names, address formats)
- Edge cases that rule-based systems miss
- Domain-specific patterns

### 4.2 Two-Stage Generation Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                    STAGE 1: Seed Generation                      │
│  LLM generates diverse base entities (names, addresses, etc.)   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                 STAGE 2: Variation Generation                    │
│  LLM generates semantically equivalent & non-equivalent pairs   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    STAGE 3: Quality Filtering                    │
│  LLM validates pairs + rule-based sanity checks                 │
└─────────────────────────────────────────────────────────────────┘
```

### 4.3 Prompt Templates

#### Generating Positive Pairs (Names)

```markdown
You are generating training data for a fuzzy matching model. 

Given a person's name, generate 5 DIFFERENT ways to write the SAME name that 
should all be considered a MATCH. Include variations like:
- Different ordering (surname first vs last)
- With/without middle name or initial
- With/without titles (Mr., Dr., etc.)
- Nickname variations
- Case variations
- Minor formatting differences

Original name: "Dr. Robert James Smith Jr."

Output as JSON array:
[
  {"variation": "...", "reasoning": "..."},
  ...
]

Important: All variations must refer to the EXACT SAME PERSON.
```

**Example Output:**
```json
[
  {"variation": "Smith, Robert J.", "reasoning": "Surname first, middle initial, no title"},
  {"variation": "Robert Smith Jr", "reasoning": "No title, no middle name, no period after Jr"},
  {"variation": "DR. ROBERT JAMES SMITH JR.", "reasoning": "All caps with title"},
  {"variation": "Bob Smith", "reasoning": "Common nickname for Robert, informal"},
  {"variation": "Smith Jr., Dr. Robert", "reasoning": "Surname and suffix first"}
]
```

#### Generating Hard Negative Pairs (Names)

```markdown
You are generating training data for a fuzzy matching model.

Given a person's name, generate 5 DIFFERENT names that are SIMILAR but refer 
to DIFFERENT PEOPLE. These should be tricky cases that might fool a naive 
matching system:
- Similar sounding names (John vs Jon)
- Same surname, different person
- Typos that change identity
- Similar but different names
- Same first name, different surname

Original name: "Dr. Robert James Smith Jr."

Output as JSON array:
[
  {"different_name": "...", "reasoning": "why this is a different person"},
  ...
]

Important: These must be genuinely DIFFERENT people, not alternative writings 
of the same name.
```

**Example Output:**
```json
[
  {"different_name": "Dr. Robert James Smith Sr.", "reasoning": "Senior vs Junior - different generation"},
  {"different_name": "Robert Smith", "reasoning": "Could be a different Robert Smith without Jr."},
  {"different_name": "Dr. Robert John Smith Jr.", "reasoning": "Different middle name - James vs John"},
  {"different_name": "Dr. Roberta James Smith", "reasoning": "Different first name - Robert vs Roberta"},
  {"different_name": "Dr. Robert James Smyth Jr.", "reasoning": "Different surname - Smith vs Smyth"}
]
```

#### Generating Address Pairs

**Positive Pairs:**
```markdown
Generate 5 different ways to write this SAME address that should all MATCH:
"Apartment 4B, 350 Fifth Avenue, Empire State Building, New York, NY 10118"

Consider:
- Different ordering of components
- Abbreviations (St., Ave., Apt., etc.)
- Including/omitting building name
- Including/omitting apartment/unit
- Different formatting of zip code
- State abbreviation vs full name
```

**Hard Negatives:**
```markdown
Generate 5 DIFFERENT addresses that are SIMILAR but NOT the same location:
"Apartment 4B, 350 Fifth Avenue, Empire State Building, New York, NY 10118"

Consider:
- Adjacent unit numbers (4A, 4C, 5B)
- Nearby street numbers (348, 352)
- Similar street names
- Same building, different unit
- Same street number, different street
```

### 4.4 Quality Control Pipeline

#### LLM-as-Judge Validation (IMPROVED - No Confirmation Bias)

**CRITICAL FIX**: Don't show judge the original label. Let judge classify independently.

```markdown
You are a quality control judge for a fuzzy matching dataset.

Classify the relationship between these values as MATCH, NO_MATCH, or AMBIGUOUS.

Value A: "Dr. Robert Smith Jr."
Value B: "Bob Smith"

Classification: [your answer]
Confidence: [High/Medium/Low]
Reasoning: [explain why]

AMBIGUOUS means: Cannot determine without additional context (e.g., could be same person or different person).
```

**Why this matters**: Original prompt created confirmation bias. Judge was more likely to agree with provided label. New prompt forces independent judgment.

**Decision Matrix:**

| Judge Says | Original Label | Action |
|------------|---------------|--------|
| Correct + High Confidence | MATCH/NO_MATCH | Keep |
| Correct + Medium Confidence | MATCH/NO_MATCH | Keep, flag for review |
| Correct + Low Confidence | MATCH/NO_MATCH | Manual review |
| Incorrect | Any | Discard or relabel |

#### Rule-Based Sanity Checks

```python
def sanity_check_pair(value_a: str, value_b: str, label: str) -> bool:
    # Exact match should always be MATCH
    if normalize(value_a) == normalize(value_b) and label != "MATCH":
        return False
    
    # Completely different lengths with MATCH label is suspicious
    if label == "MATCH" and abs(len(value_a) - len(value_b)) > len(value_a) * 0.7:
        return False  # Flag for review
    
    # Empty values
    if not value_a.strip() or not value_b.strip():
        return False
    
    return True
```

### 4.5 Tiered Model Approach for Cost Efficiency

| Task | Model | Reasoning |
|------|-------|-----------|
| Seed entity generation | GPT-4 / Claude Opus | Need high quality, diverse seeds |
| Variation generation | GPT-3.5 / Claude Haiku | High volume, simpler task |
| Quality validation | GPT-4 / Claude Opus | Critical for data quality |
| Bulk augmentation | Rule-based | Cost-free scaling |

### 4.6 Cost Estimation (REVISED - More Realistic)

| Dataset Size | LLM Gen | LLM Judge | Retries/Filter | Human Review | **Total** |
|--------------|---------|-----------|----------------|--------------|-----------|
| 1K (pilot) | $5-10 | $5-10 | $3-5 | $50-100 | **$63-125** |
| 10K pairs | $50-75 | $40-60 | $20-30 | $100-150 | **$210-315** |
| 50K pairs | $200-300 | $150-250 | $80-120 | $200-300 | **$630-970** |
| 100K pairs | $350-500 | $280-400 | $150-200 | $300-400 | **$1,080-1,500** |

**Key changes**: Added retry/filtering costs (20-30% overhead) + mandatory human review budget. Original estimates were 3-5x too low.

### 4.7 Hybrid Strategy: LLM + Rules

```
┌────────────────────────────────────────────────────────────────┐
│                      LLM-Generated Core                         │
│  • Diverse, natural variations                                  │
│  • Edge cases and nuances                                       │
│  • Domain-specific patterns                                     │
│  • ~30% of final dataset                                        │
└────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌────────────────────────────────────────────────────────────────┐
│                   Rule-Based Augmentation                       │
│  • Case variations (trivial but necessary)                     │
│  • Whitespace normalization examples                           │
│  • Systematic abbreviation expansion                           │
│  • ~50% of final dataset                                       │
└────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌────────────────────────────────────────────────────────────────┐
│                    Real Production Data                         │
│  • Actual extraction outputs (anonymized)                      │
│  • Manual annotations                                          │
│  • Failure cases from production                               │
│  • ~20% of final dataset                                       │
└────────────────────────────────────────────────────────────────┘
```

---

## 5. Model Architecture

### 5.1 Task Formulation Options

#### Option A: 3-Class Classification with Field Type Conditioning (RECOMMENDED)

```
Input: "[NAME] [CLS] John Smith [SEP] Smith, John [SEP]"
Output: MATCH (0.70) / NO_MATCH (0.05) / AMBIGUOUS (0.25)
```

**Key improvements**:
- **3 classes**: MATCH, NO_MATCH, AMBIGUOUS (flag for human review)
- **Field type tokens**: Prepend [NAME], [ADDRESS], [DATE], [NUMBER] to condition model
- Simple, fast, single forward pass

#### Option B: Dual Encoder (Use when you have repeated golden values)

```
golden_emb = Encoder(golden)  # Cache this
pred_emb = Encoder(predicted)
score = cosine(golden_emb, pred_emb)
```

**When to use**: If you compare many predictions against same golden values (e.g., dedup, many-to-one matching). Can cache golden embeddings for big speedup.

**Don't use for**: One-off comparisons (overhead not worth it).

### 5.2 UPDATED Model Architecture with Field Type Embedding

```python
import torch
import torch.nn as nn
from transformers import AutoModel

class FuzzyMatcher(nn.Module):
    def __init__(self, base_model: str = "microsoft/minilm-l6-v2", num_field_types: int = 5):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model)
        hidden_size = self.encoder.config.hidden_size

        # NEW: Field type embedding
        self.field_type_embedding = nn.Embedding(num_field_types, 64)

        # 3-class classifier: MATCH, NO_MATCH, AMBIGUOUS
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size + 64, 256),  # Concat field type
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 3)  # MATCH / NO_MATCH / AMBIGUOUS
        )

    def forward(self, input_ids, attention_mask, field_type_ids, token_type_ids=None):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        cls_output = outputs.last_hidden_state[:, 0, :]
        field_emb = self.field_type_embedding(field_type_ids)

        # Concatenate CLS token + field type embedding
        combined = torch.cat([cls_output, field_emb], dim=-1)
        return self.classifier(combined)
```

---

## 6. Normalization & Pre-processing

### 6.1 Deterministic Fast Paths (BEFORE model)

**Critical**: Handle dates/numbers deterministically. Don't waste latency on transformers for "01/15/2024" vs "2024-01-15".

```python
def normalize(value: str, field_type: str) -> str:
    """Pre-processing pipeline. MUST be well-defined and documented."""
    value = value.lower().strip()

    if field_type == "date":
        return normalize_date(value)  # Parse to canonical format
    elif field_type == "number":
        return normalize_number(value)  # Remove commas, parse units
    elif field_type == "address":
        return normalize_address(value)  # Expand abbreviations
    elif field_type == "name":
        return normalize_name(value)  # Remove titles, punctuation

    return value

def normalize_date(date_str: str) -> str:
    """Parse date to YYYY-MM-DD. Return "" if unparseable."""
    # Try common formats: ISO, US, European, etc.
    # Use dateutil.parser or similar
    pass

def normalize_number(num_str: str) -> str:
    """Remove commas, convert M/K to numbers, handle currency."""
    # "1,000" → "1000", "$1M" → "1000000"
    pass
```

### 6.2 Exact Match Bypass

```python
if normalize(golden, field_type) == normalize(predicted, field_type):
    return MatchResult(is_match=True, confidence=1.0, method="exact")
```

**Impact**: 30-50% of comparisons can skip model entirely. This is your biggest speed win.

### 6.3 Customization

Users should be able to override `normalize()` for domain-specific rules.

---

## 7. Inference Optimization Strategy

### 7.1 Optimization Techniques (in order of impact)

1. **Normalize + exact match bypass**: Skip model for 30-50% of cases
2. **Fast tokenizer** (Rust-based): HuggingFace fast tokenizers, not Python
3. **ONNX Runtime**: 2-3x speedup over PyTorch
4. **Batching**: Dynamic batching (wait up to 10ms to form batch)
5. **INT8 Quantization**: ~2x speedup, <1% accuracy drop
6. **LRU Cache**: 10K entries, 1-hour TTL

### 7.2 Realistic Latency Expectations (WITH tokenization overhead)

| Optimization Level | Cold Start | Warm (p50) | Warm (p99) |
|-------------------|------------|------------|------------|
| PyTorch + Python tok | 500ms | 15-20ms | 40ms |
| ONNX + Fast tok | 200ms | 5-8ms | 15ms |
| ONNX + INT8 | 150ms | 3-5ms | 10ms |
| Batched (size 16) | 150ms | 1-2ms | 5ms |

**Reality check**: Original estimates (0.5ms) assumed no tokenization overhead and perfect batching. Actual p50 latency: 3-8ms.

### 7.3 When to Use Dual Encoder Instead

If you're comparing against repeated golden values (>10x reuse), dual encoder + embedding cache beats cross-encoder.

### 7.4 UPDATED Inference Pipeline with Abstention

```python
class OptimizedMatcher:
    def __init__(self, match_threshold=0.75, abstain_threshold=0.60):
        self.match_threshold = match_threshold
        self.abstain_threshold = abstain_threshold  # NEW

    def match(self, golden: str, predicted: str, field_type: str) -> MatchResult:
        # Step 1: Input validation & garbage filtering
        if not golden.strip() or not predicted.strip():
            raise ValueError("Empty input")
        if len(golden) > 500 or len(predicted) > 500:
            raise ValueError("Input too long (max 500 chars)")

        # Step 2: Deterministic normalization
        norm_g = self.normalize(golden, field_type)
        norm_p = self.normalize(predicted, field_type)

        # Step 3: Exact match bypass
        if norm_g == norm_p:
            return MatchResult(is_match=True, confidence=1.0, method="exact")

        # Step 4: Check cache
        cache_key = (golden, predicted, field_type)
        if cache_key in self.cache:
            return self.cache[cache_key]

        # Step 5: Model inference with calibration
        logits = self._model_inference(golden, predicted, field_type)
        probs = softmax(logits)  # [p_match, p_no_match, p_ambiguous]

        # Step 6: Decision with abstention
        max_prob = max(probs)
        if max_prob < self.abstain_threshold:
            result = MatchResult(is_match=None, confidence=max_prob,
                               method="abstain", needs_review=True)
        elif probs[2] > 0.5:  # AMBIGUOUS class
            result = MatchResult(is_match=None, confidence=probs[2],
                               method="ambiguous", needs_review=True)
        else:
            is_match = probs[0] > probs[1]
            result = MatchResult(is_match=is_match, confidence=max_prob,
                               method="model", needs_review=False)

        # Step 7: Cache & audit log
        self.cache[cache_key] = result
        self.audit_log(golden, predicted, result)

        return result
```

**Key additions**: Input validation, garbage filtering, abstention logic, audit logging.

---

## 8. Package Architecture

### 8.1 Directory Structure

```
fuzzy_matcher/
├── __init__.py
├── matcher.py              # Main FuzzyMatcher class
├── model/
│   ├── __init__.py
│   ├── architecture.py     # Model definition
│   └── inference.py        # ONNX inference wrapper
├── training/
│   ├── __init__.py
│   ├── dataset.py          # Dataset classes
│   ├── trainer.py          # Training loop
│   └── evaluate.py         # Evaluation metrics
├── data_generation/
│   ├── __init__.py
│   ├── llm_generator.py    # LLM-based generation
│   ├── rule_generator.py   # Rule-based generation
│   ├── quality_filter.py   # Quality control
│   └── prompts/
│       ├── names.py
│       ├── addresses.py
│       ├── dates.py
│       └── numbers.py
├── utils/
│   ├── __init__.py
│   ├── normalization.py    # Text pre-processing (CRITICAL - well-defined)
│   ├── caching.py          # Result caching
│   └── calibration.py      # NEW: Temperature scaling for confidence
├── monitoring/             # NEW
│   ├── __init__.py
│   ├── metrics.py          # Latency, accuracy tracking
│   └── audit_log.py        # Decision logging
├── config.py               # Configuration
└── cli.py                  # Command-line interface (add evaluate, benchmark commands)
```

### 8.2 UPDATED Data Schema

```python
from dataclasses import dataclass
from typing import Literal, Optional

@dataclass
class TrainingPair:
    id: str
    value_a: str
    value_b: str
    label: Literal["MATCH", "NO_MATCH", "AMBIGUOUS"]  # NEW: 3-class
    field_type: Literal["name", "address", "date", "number", "other"]

    # Metadata for quality tracking
    source: Literal["llm_generated", "rule_augmented", "production", "manual"]
    generation_model: Optional[str]
    generation_prompt_version: Optional[str]

    # Quality signals
    llm_judge_confidence: Optional[float]
    llm_judge_classification: Optional[str]  # NEW: Independent judge label
    human_validated: bool = False

    # For analysis
    difficulty: Literal["easy", "medium", "hard"]
    transformation_type: Optional[str]

@dataclass
class MatchResult:
    is_match: Optional[bool]  # None if abstaining/ambiguous
    confidence: float
    field_type: Optional[str] = None
    method: str = "model"  # "exact", "model", "cached", "abstain", "ambiguous"
    needs_review: bool = False  # NEW: Flag for human review
    explanation: Optional[str] = None  # NEW: For debugging
```

---

## 9. API Design

### 9.1 UPDATED Basic Usage with Thresholds & Explain

```python
from fuzzy_matcher import FuzzyMatcher

# Initialize with configurable thresholds
matcher = FuzzyMatcher(
    model_path="path/to/model.onnx",
    use_onnx=True,
    device="cpu",
    match_threshold=0.75,      # NEW: Configurable per use case
    abstain_threshold=0.60     # NEW: Low confidence → abstain
)

# Single comparison
result = matcher.match("John Smith", "Smith, John", field_type="name")
# Returns: MatchResult(is_match=True, confidence=0.97, method="model", needs_review=False)

# With explain mode (debugging)
result = matcher.match(
    golden="123 Main St, Apt 5",
    predicted="Apt 5, 123 Main Street",
    field_type="address",
    explain=True  # NEW
)
print(result.explanation)
# "MATCH (conf=0.92). Detected: address reordering, abbreviation expansion (St→Street)"

# Async API for async applications
import asyncio
async with AsyncFuzzyMatcher(...) as matcher:
    result = await matcher.match_async("A", "B", field_type="name")
```

### 9.2 Batch Processing with Streaming

```python
# Batch comparison
results = matcher.match_batch([
    ("John Smith", "Smith, John", "name"),
    ("123 Main St", "123 Main Street", "address"),
    ("2024-01-15", "January 15, 2024", "date")
])

# NEW: Streaming for large batches (doesn't load all in memory)
for result in matcher.match_batch_streaming(pairs_generator):
    if result.needs_review:
        send_to_human_review(result)
```

### 9.3 Training API

```python
from fuzzy_matcher.training import Trainer, TrainingConfig

config = TrainingConfig(
    base_model="microsoft/deberta-v3-small",
    learning_rate=2e-5,
    batch_size=32,
    epochs=3,
    warmup_ratio=0.1,
)

trainer = Trainer(config)
trainer.train(
    train_data="path/to/train.jsonl",
    val_data="path/to/val.jsonl",
    output_dir="path/to/output"
)
```

### 9.4 Data Generation API

```python
from fuzzy_matcher.data_generation import LLMGenerator, RuleGenerator

# LLM-based generation
llm_gen = LLMGenerator(
    provider="openai",  # or "anthropic"
    model="gpt-4",
    api_key="..."
)

# Generate name variations
pairs = llm_gen.generate_name_pairs(
    seeds=["John Smith", "Maria Garcia"],
    positive_per_seed=5,
    negative_per_seed=3
)

# Rule-based augmentation
rule_gen = RuleGenerator()
augmented = rule_gen.augment(pairs, multiplier=3)
```

---

## 10. Evaluation Strategy

### 10.1 UPDATED Metrics (Business Risk Aligned)

| Metric | Description | Target | Why |
|--------|-------------|--------|-----|
| **Precision @ 90% Recall** | Precision when recall=90% | >92% | Asymmetric cost: FP expensive |
| **F1 by field type** | Per-field performance | >93% | Ensure no field ignored |
| **Calibration Error (ECE)** | Confidence calibration quality | <0.05 | Confidence must be trustworthy |
| **Abstention Rate** | % flagged for review | 5-10% | Balance automation vs quality |
| **Latency p50/p99** | Warm inference time | <8ms / <20ms | Realistic targets |
| **Fairness (by region)** | F1 on intl names | >90% | Avoid bias vs non-Western names |

**Critical**: Don't just track accuracy. Track precision-at-recall curves per field type based on business cost of errors.

### 10.2 Test Set Composition (Human-Verified)

- **Gold set (500+ pairs)**: Manually annotated by 2+ annotators, resolve disagreements
- **Per-field slices**: 100+ examples per field type
- **International names**: Arabic, Chinese, Japanese, Hindi, African names
- **Adversarial set**: Intentionally tricky cases discovered from production failures
- **Regression set**: Historical failures that must never break again

### 10.3 Error Analysis Process (Ongoing)

**MANDATORY**: Weekly error analysis on production failures

1. Sample 50-100 false positives + false negatives from production
2. Categorize by failure type (e.g., "fails on titles", "struggles with unit numbers")
3. Generate 50+ similar examples using LLM
4. Add to training set + retrain
5. Verify fix on regression set

### 10.4 Evaluation Code

```python
from fuzzy_matcher.training import evaluate

results = evaluate(
    model=matcher,
    test_data="path/to/test.jsonl",
    metrics=["accuracy", "precision", "recall", "f1", "latency"]
)

print(results.summary())
# Accuracy: 96.2%
# Precision: 95.8%
# Recall: 96.5%
# F1: 96.1%
# Latency p50: 3.2ms
# Latency p99: 8.1ms
```

---

## 11. Security & Privacy

### 11.1 PII Handling in Training Data

- **Anonymization**: Production logs MUST be PII-scrubbed before use
- **Synthetic data preferred**: Use LLM-generated data > real data when possible
- **Access control**: Training data stored with encryption at rest, access logged
- **Retention policy**: Delete training data after model training (keep only model weights)

### 11.2 Model Security

- **Model inversion risk**: Low (not a generative model), but monitor
- **Prompt injection**: LLM data generation pipeline vulnerable - validate/sanitize all LLM outputs
- **Input validation**: Max length limits, character whitelist, prevent adversarial inputs

### 11.3 Audit Requirements

- Log all decisions to audit trail (who, what, when, result)
- Enable replay of decisions for compliance

---

## 12. Operational Monitoring

### 12.1 Production Metrics Dashboard

**Real-time tracking**:
- Request rate, latency (p50/p95/p99), error rate
- Cache hit rate (target: >40%)
- Exact match bypass rate (target: >30%)
- Abstention rate (target: 5-10%)
- Confidence distribution (detect drift)

### 12.2 Alerts

| Condition | Alert | Action |
|-----------|-------|--------|
| P99 latency >50ms | Warning | Check for batch size issues |
| Error rate >5% | Critical | Investigate immediately |
| Abstention rate >15% | Warning | Model may be degrading |
| Confidence drift | Info | Consider retraining |

### 12.3 Model Drift Detection

- Track weekly F1 on held-out production sample
- If F1 drops >3%, trigger review + potential retrain
- Compare confidence distributions (KL divergence)

---

## 13. Failure Modes & Limitations

### 13.1 Known Limitations

**Out of scope**:
- Fuzzy matching on paragraphs/long text (designed for short fields)
- Real-time streaming (batched/async only)
- Non-Latin scripts without training data (need international coverage)
- Heavily abbreviated text ("JSmith" vs "John Smith" - may fail)

**Performance degradation**:
- Very rare names/addresses (not in training distribution)
- Mixed languages in single field ("José Smith-张")
- OCR errors with >30% character corruption

### 13.2 Failure Handling Strategy

- **Graceful degradation**: If model fails, fall back to strict equality
- **Human-in-loop**: Flag low-confidence cases for review
- **Continuous improvement**: Failed cases → generate similar examples → retrain

---

## 14. Implementation Roadmap (REVISED - More Realistic)

### Phase 0: Validation & Setup (Week 1-2)

- [ ] **Latency benchmark**: Test MiniLM/DeBERTa with tokenization in target environment
- [ ] **Choose base model**: Based on actual latency, not paper claims
- [ ] Set up dev environment + experiment tracking
- [ ] Generate 1K pilot dataset + manually validate ALL
- [ ] Measure LLM-judge accuracy on pilot

**Gate**: If judge accuracy <90% or latency >10ms, adjust before continuing

### Phase 1: Data Generation (Week 3-5)

- [ ] Generate 10K pairs (LLM + rules)
- [ ] Train initial model on 10K
- [ ] **Gate**: If F1 <85%, fix data before scaling
- [ ] Scale to 100K pairs
- [ ] Create human-verified test set (500+ pairs)

### Phase 2: Model Training (Week 6-8)

- [ ] Implement 3-class architecture with field type embedding
- [ ] Train on full dataset
- [ ] Calibrate confidence scores (temperature scaling)
- [ ] Error analysis + targeted data generation
- [ ] Train v2 with fixes

### Phase 3: Inference Optimization (Week 9-11)

- [ ] Implement normalization pipeline
- [ ] Export to ONNX + quantization
- [ ] Build abstention logic + caching
- [ ] Benchmark: target <8ms p50, <20ms p99
- [ ] **Gate**: If missing targets, consider dual encoder

### Phase 4: Production Readiness (Week 12-14)

- [ ] Implement API (sync + async)
- [ ] Add monitoring, audit logging
- [ ] Input validation + security hardening
- [ ] Unit + integration tests
- [ ] Load testing

### Phase 5: Deployment (Week 15-16)

- [ ] Containerization (Docker)
- [ ] API serving (FastAPI)
- [ ] Monitoring dashboards
- [ ] Deploy to staging → prod

### Phase 6: Ongoing Operations (Continuous)

- [ ] Weekly error analysis
- [ ] Monthly retraining
- [ ] A/B testing new models
- [ ] Drift monitoring

**Total timeline**: 16 weeks to production (vs original 6 weeks)

---

## 15. Open Questions & Next Steps

### Decisions Needed Before Implementation

1. **LLM Provider**: Which provider for data generation?
   - OpenAI (GPT-4, GPT-3.5)
   - Anthropic (Claude Opus, Claude Haiku)
   - Open-source (Llama, Mistral)

2. **Entity Type Priority**: Which to implement first?
   - Names (most common)
   - Addresses (most complex)
   - Dates (well-defined transformations)
   - Numbers (straightforward)
   - Custom domain fields

3. **Target Dataset Size**: Affects cost and training time
   - 10K pairs (~$30) - MVP
   - 50K pairs (~$130) - Production ready
   - 100K pairs (~$250) - High accuracy

4. **Domain-Specific Requirements**:
   - Medical records?
   - Legal documents?
   - Financial data?
   - International formats?

5. **Deployment Environment**:
   - Cloud API?
   - On-premise?
   - Edge devices?
   - Batch processing vs real-time?

### Critical Next Steps (Do These FIRST)

1. **Benchmark latency**: Test MiniLM + DeBERTa in your actual environment with tokenization
2. **1K pilot**: Generate + manually validate 1K pairs to validate LLM-judge approach
3. **Measure judge accuracy**: Compare LLM judge vs human labels on pilot
4. **Define normalize()**: Specify exact normalization rules per field type
5. **Set cost budget**: Allocate 2-3x initial estimates for data generation
6. **Human annotation budget**: Hire annotators for 500+ test samples

**DO NOT**:
- Generate 100K pairs upfront without validating 1K pilot first
- Commit to a model without actual latency benchmarks
- Skip human verification of test set

---

## Appendix A: Sample Prompts

### Master System Prompt

```markdown
You are an expert at understanding when two text values represent the same entity.
You are generating training data for a machine learning model.

Quality Requirements:
- Variations must be realistic (things humans would actually write)
- Include edge cases but not absurd examples
- Consider cultural variations (international names, address formats)
- Include examples with unicode characters, accents, special characters
```

### Full Name Generation Prompt

```markdown
Given a person's name, generate 5 DIFFERENT ways to write the SAME name that 
should all be considered a MATCH. Include variations like:
- Different ordering (surname first vs last)
- With/without middle name or initial
- With/without titles (Mr., Dr., etc.)
- Nickname variations
- Case variations
- Minor formatting differences

Original name: "{name}"

Output as JSON array:
[
  {{"variation": "...", "reasoning": "..."}},
  ...
]

Important: All variations must refer to the EXACT SAME PERSON.
```

---

## Appendix B: Iterative Improvement Loop

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Train     │────▶│   Deploy    │────▶│   Collect   │
│   Model     │     │   Model     │     │   Failures  │
└─────────────┘     └─────────────┘     └─────────────┘
       ▲                                       │
       │                                       ▼
       │                              ┌─────────────┐
       │                              │  LLM Gen    │
       │                              │  Similar    │
       └──────────────────────────────│  Examples   │
                                      └─────────────┘
```

When the model fails on a production case:
1. Send the failure case to LLM
2. Ask LLM to generate 10 similar examples
3. Add to training set
4. Retrain model

---

## Summary of Key Improvements (Dec 1, 2025 Update)

### Major Changes

1. **AMBIGUOUS class**: Added 3rd class for borderline cases that need human review
2. **Field type conditioning**: Model now uses field type embeddings for better accuracy
3. **Abstention strategy**: System can flag low-confidence predictions instead of forcing decisions
4. **Deterministic fast paths**: Handle dates/numbers with rules, not ML
5. **Improved LLM-judge**: Removed confirmation bias by not showing original labels
6. **Realistic cost estimates**: 3-5x higher to account for retries, filtering, human review
7. **Phased data generation**: 1K pilot → 10K → 100K with quality gates
8. **Realistic latency targets**: Updated from 0.5ms to 3-8ms accounting for tokenization
9. **Business-aligned metrics**: Precision@Recall, calibration, fairness, not just accuracy
10. **New sections**: Security, Monitoring, Failure Modes, Error Analysis process
11. **Extended timeline**: 16 weeks vs 6 weeks (more realistic for production)

### Philosophy Shifts

- **Pilot before scale**: Validate with 1K samples before generating 100K
- **Benchmark before commit**: Test actual latency before choosing model
- **Human oversight critical**: Manual validation of test sets is mandatory
- **Abstention is OK**: Better to flag uncertain cases than force wrong decisions
- **Continuous improvement**: Weekly error analysis → targeted data generation → retrain

---

*Document generated from design discussion on December 1, 2025*
*Updated with professional review feedback on December 1, 2025*

