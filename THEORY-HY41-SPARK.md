# Hy4.1-flash-INT4 Batched Decode Ceilings on 2× DGX Spark (`sm_121a`, TP=2)

## 1. Bytes read per decode step

Every active slot contributes one token row to a shared forward pass. Dense weights are read once per step whatever the
number of rows. MoE experts are read once per distinct expert, so their cost grows with the number of rows.

| Component (per rank) | Bytes per step |
|---|---:|
| Dense weights (attention, shared experts, routers, Engram gates, LM head) | 5.20 GB |
| One expert (INT4 group-128, gate + up + down) | 3.65 MB |
| Routed experts, 1 row (8 of 256 local per layer, 41 layers) | 1.20 GB |

With independent routing, `B` rows touch `512 × (1 − (1 − 16/512)^B)` distinct experts per layer, half of them on each rank.

## 2. Ceilings at 240 GB/s

| B | Distinct experts per rank and layer | GB per step per rank | Step (ms) | Aggregate (tok/s) | Per stream (tok/s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 8.0 | 6.402 | 26.67 | 37.5 | 37.5 |
| 2 | 15.8 | 7.561 | 31.50 | 63.5 | 31.7 |
| 4 | 30.5 | 9.773 | 40.72 | 98.2 | 24.6 |
| 8 | 57.4 | 13.796 | 57.49 | 139.2 | 17.4 |

These figures exclude KV reads, RDMA all-reduce and kernel launch overhead, so a real step always takes longer.
Correlated routing between slots lowers the number of distinct experts and raises the ceiling slightly.
The ceilings apply to one token per slot and step. Accepted draft tokens are not counted.
