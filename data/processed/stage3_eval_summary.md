# Stage 3 Classification Evaluation (`mobilenetv3_large_100`)

- **Checkpoint:** `weights/mobilenetv3_demo_best.pt`
- **Khana-30 Test (`n=7936`):** Top-1 = **88.04%** | Top-3 = **96.51%** | Top-5 = **98.32%** | Macro Acc = **88.57%**
- **CPU Latency (batch=1):** mean `12.73 ms` (p50 `12.59 ms`, p95 `14.24 ms`)
- **GPU Latency (batch=1):** mean `6.58 ms` (p50 `6.39 ms`, p95 `8.82 ms`)
- **Cross-Source Web Domain Test (`web_estimated`, `n=21`):** Top-1 = **80.95%** (drop `+7.09 pp`) | Top-3 = **100.00%** | Flagged `<70%` conf: `2/21`
- **Classes below 70% accuracy:** None (`30/30` classes >= 70%)
