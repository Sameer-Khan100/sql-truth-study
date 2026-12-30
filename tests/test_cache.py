import torch
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM

from sql_truth.modules.llm.cache import same_content, with_room


@torch.inference_mode()
def test_reserved_cache_gives_the_same_scores_as_reading_everything_at_once() -> None:
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=50,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = Qwen2ForCausalLM(config).eval()
    tokens = torch.randint(0, 50, (1, 20))
    shared = DynamicCache(config=config)
    model(input_ids=tokens[:, :8], past_key_values=shared)
    cache = same_content(shared)
    model(input_ids=tokens[:, 8:12], past_key_values=cache)
    cache = with_room(cache, rows=3, room=10)
    for step in range(12, 20):
        last = model(input_ids=tokens[:, step : step + 1].repeat(3, 1), past_key_values=cache)
    expected = model(input_ids=tokens).logits[0, -1]
    for row in last.logits[:, -1]:
        torch.testing.assert_close(row, expected, atol=1e-5, rtol=1e-4)
    assert shared.get_seq_length() == 8
