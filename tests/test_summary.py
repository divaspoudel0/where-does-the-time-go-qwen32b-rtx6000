from llmprof import io


def test_write_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(io.config, "SUMMARY", tmp_path)
    path = io.write_summary("example.csv", [{"a": 1, "b": 2}], ["a", "b"])
    assert path.name == "example.csv"
    assert path.read_text(encoding="utf-8").splitlines()[0] == "a,b"
