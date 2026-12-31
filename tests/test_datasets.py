import json
from dataclasses import replace

import pytest

from benchmark.datasets import SOURCE, prepare
from config import Settings


def questions(path):
    return [json.loads(row)["question"] for row in path.read_text().splitlines()]


def external(path, count):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"question": f"Q{i}"}) + "\n" for i in range(count)))
    return path


def test_external_snapshot_and_count(tmp_path):
    source = external(tmp_path / "external.jsonl", 5)
    cfg = Settings(dataset_type="normal", dataset=source, max_batch_size=3)
    saved = prepare(cfg, tmp_path / "first")
    assert saved.count == 5 and saved.warmup is None and saved.warmup_count == 0
    limited = prepare(replace(cfg, num_prompts=3), tmp_path / "second")
    source.write_text("")
    assert questions(limited.full) == ["Q0", "Q1", "Q2"]
    assert questions(saved.full) == ["Q0", "Q1", "Q2", "Q3", "Q4"]
    assert all(json.loads(line)["answer"] == "none" for line in limited.full.read_text().splitlines())


def test_reverse_alternating_blocks_preserves_warmup_and_source(tmp_path):
    cfg = Settings(
        dataset_type="prefix_cache",
        dataset=external(tmp_path / "source.jsonl", 10),
        dataset_prefix=external(tmp_path / "prefix.jsonl", 4),
        max_batch_size=3,
        dp=2,
        prefix_num=2,
        repeat_rate=1,
        prefix_test=True,
        reverse_dataset=True,
    )
    saved = prepare(cfg, tmp_path / "run")
    assert questions(saved.full) == [f"Q{i}" for i in (3, 2, 1, 0, 4, 5, 6, 7, 9, 8)]
    assert questions(cfg.dataset) == [f"Q{i}" for i in range(10)]
    assert questions(saved.warmup) == [f"Q{i}" for i in range(4)]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "有效数据"),
        ("[]", "question"),
        ("{}", "question"),
        ('{"question":"  "}', "question"),
        ("{invalid}", "JSON"),
        ('{"question":"ok"}', "并发上限"),
    ],
)
def test_reject_invalid_external(tmp_path, content, message):
    source = tmp_path / "source.jsonl"
    source.write_text(content)
    cfg = Settings(dataset_type="normal", dataset=source, max_batch_size=2)
    with pytest.raises(ValueError, match=message):
        prepare(cfg, tmp_path / "run")


def test_external_mix_manifest(tmp_path):
    source = external(tmp_path / "mix" / "full.jsonl", 3)
    cfg = Settings(dataset_type="prefix_cache", dataset=source, max_batch_size=2, prefix_test=True)
    with pytest.raises(ValueError, match="dataset_prefix"):
        prepare(cfg, tmp_path / "no_prefix")
    cfg = replace(cfg, dataset_prefix=external(tmp_path / "mix" / "prefix.jsonl", 1))
    meta = source.with_name("manifest.json")
    meta.write_text(json.dumps({"dp": 1, "seed": 1, "data_num": 3, "prefix_num": 1, "h_eff": 0.375}))
    assert prepare(cfg, tmp_path / "ok").repeat_rate == 0.375
    with pytest.raises(ValueError, match="seed"):
        prepare(replace(cfg, seed=2), tmp_path / "bad_seed")
    with pytest.raises(ValueError, match="data_num"):
        prepare(replace(cfg, num_prompts=2), tmp_path / "bad_count")
    with pytest.raises(ValueError, match="有效数据"):
        prepare(replace(cfg, num_prompts=4), tmp_path / "too_few")
    cfg.dataset_prefix.write_text("")
    with pytest.raises(ValueError, match="有效数据"):
        prepare(cfg, tmp_path / "empty_prefix")


@pytest.fixture
def generated(tmp_path, monkeypatch):
    # Exercise the actual submodule in a subprocess with a dependency-free character tokenizer.
    if not (SOURCE / "generate_dataset.py").is_file():
        pytest.skip("需要初始化 aisbench_auto_tools_prefix 子模块")
    (tmp_path / "torch.py").write_text("def manual_seed(seed): pass\n")
    (tmp_path / "transformers.py").write_text(
        """
class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, path):
        return cls()

    def __len__(self):
        return 26

    def encode(self, text, **kwargs):
        return [ord(ch) - 65 for ch in text]

    def decode(self, ids, **kwargs):
        return ''.join(chr(value + 65) for value in ids)
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    return Settings(
        dataset_type="prefix_cache",
        path=tmp_path,
        max_batch_size=2,
        dataset_path=tmp_path / "state",
        input_len=64,
        dp=2,
        prefix_num=2,
        prefix_test=True,
    )


@pytest.mark.parametrize("rate", [0, 0.5, 1])
def test_prefix_generation(generated, tmp_path, capsys, rate):
    saved = prepare(replace(generated, repeat_rate=rate), tmp_path / "run")
    assert saved.count == 8
    assert saved.warmup_count == (4 if rate else 2)
    assert saved.repeat_rate == rate
    full = questions(saved.full)
    warm = questions(saved.warmup)
    assert all(len(text) == 64 for text in full)
    if rate:
        assert warm[0] == warm[1] and warm[2] == warm[3]
        assert all(len(text) == 64 * rate for text in warm)
        assert all(text.startswith(tuple(warm)) for text in full)
    else:
        assert not {text[:3] for text in full}.intersection(text[:3] for text in warm)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("mode", ["shared", "per_tier"])
def test_mix(generated, tmp_path, mode):
    cfg = replace(generated, length_mix="256:50:0.5,512:50:0.75", prefix_mode=mode)
    saved = prepare(cfg, tmp_path / "run")
    assert saved.warmup_count == (8 if mode == "per_tier" else 4)
    assert saved.repeat_rate == pytest.approx(2 / 3)
    assert [len(q) for q in questions(saved.full)] == [256] * 4 + [512] * 4


def test_ordinary_mix_and_invalid_mix(generated, tmp_path):
    cfg = replace(generated, length_mix="256:50,512:50")
    saved = prepare(cfg, tmp_path / "run")
    assert saved.repeat_rate == 0 and saved.warmup_count == 2
    assert [len(q) for q in questions(saved.warmup)] == [512, 256]
    with pytest.raises(RuntimeError, match="档位"):
        prepare(replace(cfg, length_mix="8:100:0.5"), tmp_path / "bad")


@pytest.mark.parametrize(
    "spec",
    [
        dict(length_mean=80, length_std=0),
        dict(length_min=80, length_max=80),
        dict(length_mix="80:100"),
    ],
)
def test_normal_variable(generated, tmp_path, spec):
    cfg = replace(generated, dataset_type="normal", prefix_test=False, num_prompts=5, **spec)
    saved = prepare(cfg, tmp_path / "run")
    assert saved.warmup is None and saved.count == 5
    assert [len(q) for q in questions(saved.full)] == [80] * 5


def test_corpus_history_reset_and_fixed_seed(generated, tmp_path):
    cfg = replace(generated, repeat_rate=1, prefix_num=1)
    history = cfg.dataset_path / "picked_ids.txt"
    history.parent.mkdir()
    history.write_text("5\n6\n")
    first = prepare(replace(cfg, prefix_seed=3), tmp_path / "one")
    assert history.read_text() == "5\n6\n"
    prepare(cfg, tmp_path / "two")
    assert len(history.read_text().splitlines()) == 3
    prepare(replace(cfg, reset_corpus=True), tmp_path / "three")
    assert len(history.read_text().splitlines()) == 1
    last = prepare(replace(cfg, prefix_seed=3), tmp_path / "four")
    assert questions(first.full) == questions(last.full)
