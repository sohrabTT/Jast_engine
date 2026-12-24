# Target Models

## Constraints

- CPU-only laptop with 16 GB RAM.
- No discrete GPU.
- Must be downloadable later with user approval.

## Candidate Families

| Family | Typical Size | Quantization | Notes |
|--------|--------------|--------------|-------|
| Qwen2.5 | 0.5B, 1.5B, 3B | Q4_K_M, Q8_0 | Good CPU performance, permissive license |
| Llama 3.2 | 1B, 3B | Q4_K_M | Meta license; check terms |
| Gemma 2 | 2B | Q4_K_M | Google license; check terms |
| Phi-3.5-mini | 3.8B | Q4_K_M | Microsoft license; check terms |

## Selection Criteria

- Fits in 16 GB RAM with quantization.
- Supports text generation.
- Has GGUF or safetensors format.
- License allows commercial use.
- Community and tooling support.

## MVP Model

A 1B-3B quantized model from Qwen2.5 or Llama 3.2 is preferred because they are widely used and have good CPU inference support.

## Deferred

- MoE models
- Multimodal models
- Models larger than 8B
- Custom fine-tuned models
