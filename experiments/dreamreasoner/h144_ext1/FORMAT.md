# H144-Pilot · Frozen-state reproducibility

This is an activation replay of 59 contexts from 32 tasks. There are 64 historical source records.
B means BF16, Q means QuMix K4/V4, K means dLLM-KVQ K4/V4. No tokens are sampled for continuation.
The three evaluations use identical prompt, committed prefix, visible block tokens and masks.
The source categories are balanced by design. Neither frequencies nor final answer accuracy are estimands.

## Reproduction

Run build.py with H144_Pilot64.zip from H144-Offline in Downloads. The generated start command targets ext1 with the archived local DreamReasoner environment and original calibration. The server verifies package, input histories, model code, environment versions, policy and calibration. On restart only uncommitted inputs are computed. An invalid committed checksum stops the queue. FINISHED means collection and ZIP verification completed. Check summary.txt for REVIEW counts.

Rebuild each cache from scratch twice. Replay prefill and each completed block at the original boundary, using the archived final IDs. Intermediate non-writing denoising forwards are skipped. For dLLM-KVQ, rebuild protection on the first masked state of every block, then append raw new K/V from the quantized trajectory. For QuMix, replay the observer and first-256 refresh on each write. BF16 is an independent mirror on this prefix. Observe the target before revealing any more positions.

anchors_check.csv compares all masked token IDs, probabilities, unique winners and historical K4/V4 decoder outputs at saved positions of layers 8, 17, 26, 35. BF16 has historical predictions only. modes.csv identifies which additional K4/V4 evaluations have no historical anchor. Repeat checks include all saved arrays bytewise, exact predictions and SHA256 of full effective and pre-quantization caches. A failed anchor or repeat marks the entire context REVIEW. Retain all such records for diagnosis and filter them from matched analyses. This does not establish historical identity at unobserved layers.

## Output layout

The summary ZIP includes inputs, code, predictions, validation, hashes and per-head energy totals. The full ZIP also includes tensors. Each results/<input_sha>/state.json contains evaluation metadata and predictions in hidden position order, plus the independent repeat. done.json checksums the local payloads, including tensors omitted from the summary. repeat.npz is saved on repeat disagreement.

In tensors.npz, B_, Q_, K_ prefix the mode. hidden, attention and heads are raw BF16 bits as uint16 [layer,32,channels]. Decode with (u.astype('<u4') << 16).view('<f4'). Hidden is the decoder output before final normalization. Attention is the self-attention output after projection, before the residual. Heads is the concatenated input to the output projection, in model head order. Read head counts from env.config. These are outputs, not attention probability matrices.

For Q and K, keys_sq and values_sq are float32 [layer,KV head,prefix position,5]. Keys are post-RoPE. Let X be the cache consumed at this step, Y the pre-quantization tensor originally produced on this quantized trajectory, Z the independent BF16 cache. The channels are squared L2 over head coordinates of X-Z, X-Y, Y-Z, Z and Y respectively. Total squared error contains a cross term. The local component includes conversion and rounding. The propagated component includes all upstream differences. keys_recent and values_recent contain signed FP32 residuals [layer,2,KV head,32,head_dim] for the last committed block in order X-Z and X-Y. Older positions retain norms only. There is no separate K-only or V-only causal intervention.

Kinds compare the two leaders and the predicted tokens at both leaders. Mixed requires both a leader change and a token difference at one of these positions. Pure requires a leader change and identical tokens at these two positions. A tied leader is flagged separately. This diagnostic is independent of whether the other quantizer would have triggered the original gate.
