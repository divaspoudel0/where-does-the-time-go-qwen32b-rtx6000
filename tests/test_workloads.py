from llmprof import workloads


def test_exact_length():
    ids = workloads.make_input_ids(100, 42, seed=1)
    assert ids.numel() == 42
    batch = workloads.make_batch(100, 7, 3, seed=2)
    assert tuple(batch.shape) == (3, 7)


def test_excludes_specials():
    ids = workloads.make_input_ids(50, 10, seed=1, special_token_ids={0, 1})
    assert all(token not in (0, 1) for token in ids.tolist())


def test_real_text_exact_length():
    class Tokenizer:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [i % 97 for i in range(len(text.split()))]}

    ids = workloads.make_real_text_ids(Tokenizer(), 20, seed=1)
    assert ids.numel() == 20
