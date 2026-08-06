from llmprof import stats


def test_flag_outliers():
    assert stats.flag_indices([10, 10, 11, 100], factor=3.0) == [3]


def test_summarize_keeps_all_rows():
    result = stats.summarize([10, 10, 11, 100])
    assert result["n"] == 4
    assert result["n_flagged"] == 1
    assert result["n_non_suspect"] == 3
    assert result["median_non_suspect"] == 10
