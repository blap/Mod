# Flash Attention Benchmark Report Template
## Configuration
| Parameter | Value |
|-----------|-------|
| Batch Size | [batch_size] |
| Num Heads | [num_heads] |
| Sequence Length | [seq_len] |
| Head Dimension | [head_dim] |
| GPU | [gpu_name] |
| Compute Capability | [compute_major].[compute_minor] |
## Results Summary
| Kernel | Time (ms) | Std (ms) | TFLOPS | Tokens/sec | Max Rel Error | Validation |
|--------|-----------|----------|--------|------------|---------------|------------|
| Flash Attention V1 | - | - | - | - | - | - |
| Flash Attention V2 | - | - | - | - | - | - |
| Flash Attention V3 | - | - | - | - | - | - |
| Flash Attention V4 | - | - | - | - | - | - |
## Speedup Analysis
| Comparison | Speedup | Improvement |
|------------|---------|-------------|
| V2 vs V1 | - | - |
| V3 vs V1 | - | - |
| V4 vs V1 | - | - |
## Methodology
1. Warmup: 10 kernel executions
2. Measurement: 100 timed executions
3. Validation: Output comparison vs V1 reference
4. TFLOPS: 2 * batch * heads * seq^2 * dim / (time * 1e12)
