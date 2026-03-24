# Flash Attention Benchmark Report

## Configuration

- **GPU:** NVIDIA GeForce MX330 (sm_6.1)
- **Batch Size:** 2
- **Num Heads:** 8
- **Sequence Length:** 128
- **Head Dimension:** 64

## Results

| Kernel | Avg (ms) | StdDev (ms) | TFLOPS | Tokens/s | Status |
|--------|----------|-------------|--------|------------|--------|
| Flash Attention V1 | 7.791 | 0.234 | 0.43 | 262874 | PASS |
| Flash Attention V2 | 7.645 | 0.045 | 0.44 | 267896 | FAIL |
| Flash Attention V3 | 17.125 | 0.592 | 0.20 | 119594 | FAIL |
| Flash Attention V4 | 18.122 | 0.662 | 0.19 | 113013 | FAIL |

## Speedup Analysis

- Flash Attention V2: 1.02x speedup
- Flash Attention V3: 0.45x speedup
- Flash Attention V4: 0.43x speedup
