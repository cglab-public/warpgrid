# Using the original BF16 n-grams

Set `WARPGRID_Q4_NGRAM_BF16` to a single safetensors file or a directory
with the original Qwen4-35B-A3B safetensors index and its referenced files.
An index containing just the 128 `ngram_embedding.shard_*.weight` entries
also works.

Use the same model revision and tokenizer as the NVFP4 checkpoint.
The loader checks each shard's name, BF16 dtype and shape against the main
checkpoint. It keeps the hash parameters, projections and all other weights
from the main model.

The external table requires host staging. Set `WARPGRID_Q4_NVME_PLE=1`
explicitly when more than 56 GiB of VRAM is free at startup.

```bash
export WARPGRID_Q4_NGRAM_BF16=/models/qwen4-ngram-bf16
export WARPGRID_Q4_NVME_PLE=1
export WARPGRID_Q4_KV_STREAM=1 WARPGRID_Q4_COLD_POOL=512 WARPGRID_Q4_PREFIX_GB=0
./tests/test_qwen4_rocm_prefill /models/qwen4-nvfp4
python3 tests/test_qwen4_chat.py
./warpgrid --model /models/qwen4-nvfp4 --max-slots 1 --max-chunk 2048 \
  --max-seq-len 393216 --bench --bench-prefill 393216
```

Look for `128 BF16 shards` and `direct BF16 upload` at startup. Each chunk
copies 8 MiB directly into the BF16 embedding buffer. The integration test
checks the final token's 16 rows on the GPU against the external table.
The bitwise comparison between the reference and optimized paths uses the
same table in both runs. Switching table precision can change the logits.
Run `unset WARPGRID_Q4_NGRAM_BF16` to return to the original FP8 table.
