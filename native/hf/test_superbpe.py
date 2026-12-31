"""Independent binding tests included in the Tokenizers contribution patch."""

import pickle

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers


def test_superbpe_across_splits_and_save(tmp_path):
    base = models.BPE({"a": 0, "b": 1}, [])
    model = models.SuperBPE(base, [(0, 1), (2, 0)], id_map=[1, 0, 3, 2])
    tokenizer = Tokenizer(model)
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    path = str(tmp_path / "tokenizer.json")
    tokenizer.save(path)
    for tok in (tokenizer, Tokenizer.from_file(path), pickle.loads(pickle.dumps(tokenizer))):
        assert isinstance(tok.model, models.SuperBPE)
        row = tok.encode("a b a")
        assert row.ids == [2]
        assert row.offsets == [(0, 5)]
        assert row.tokens == ["aba"]
        assert tok.encode("a", "b").ids == [1, 0]
        assert tok.encode_batch_fast(["a b", "a b a"])[0].ids == [3]
        assert tok.token_to_id("aba") == 2


def test_superbpe_control_policy_and_validation():
    base = models.BPE({"<c>": 0, "<": 1, "c": 2, ">": 3}, [])
    model = models.SuperBPE(base, [(1, 2)], reserved=1, literal_special_tokens=True)
    tokenizer = Tokenizer(model)
    tokenizer.add_special_tokens(["<c>"])
    restored = Tokenizer.from_str(tokenizer.to_str())
    assert restored.encode("<c>").ids == [4, 3]
    assert restored.decode([0]) == ""
    restored.encode_special_tokens = False
    assert restored.encode("<c>").ids == [0]
    with pytest.raises(ValueError):
        models.SuperBPE(base, [(0, 1)], reserved=1)
    with pytest.raises(ValueError):
        models.SuperBPE(base, [(1, 4)])
    with pytest.raises(ValueError):
        models.SuperBPE(base, [], id_map=[0, 1, 2, 2])
