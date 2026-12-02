import torch, json, sys
from transformers.models.qwen3_5_moe import configuration_qwen3_5_moe as C, modeling_qwen3_5_moe as M

out = sys.argv[1]
tc = dict(
    hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    vocab_size=151936, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
    shared_expert_intermediate_size=32, linear_num_key_heads=2, linear_key_head_dim=8,
    linear_num_value_heads=4, linear_value_head_dim=8, linear_conv_kernel_dim=4,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    max_position_embeddings=4096, rms_norm_eps=1e-6, tie_word_embeddings=False,
    rope_parameters={"rope_theta": 10000000, "rope_type": "default", "partial_rotary_factor": 0.25,
                     "mrope_section": [1, 1, 2], "mrope_interleaved": True},
    mtp_num_hidden_layers=0, attn_output_gate=True,
)
cfg = C.Qwen3_5MoeConfig(
    text_config=tc,
    vision_config=dict(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=64, num_position_embeddings=16),
)
torch.manual_seed(0)
m = M.Qwen3_5MoeForConditionalGeneration(cfg)
with torch.no_grad():
    for n, p in m.named_parameters():
        p.copy_(torch.randn_like(p) * 0.1)
m = m.to(torch.bfloat16)
m.save_pretrained(out, safe_serialization=True)
print([n for n, _ in m.named_parameters() if "layers.0." in n or "layers" not in n and "visual" not in n])
