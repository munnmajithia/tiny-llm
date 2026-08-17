from tiny_llm.eval.loss import perplexity
from tiny_llm.eval.results import load_result
from tiny_llm.report.generate import README, RESULTS_DIR, build_section


def test_committed_results_exist() -> None:
    assert sorted(RESULTS_DIR.glob("*.json"))


def test_committed_run_shows_learning() -> None:
    result = load_result(RESULTS_DIR / "fixture.json")
    assert result["final_val_loss"] < result["baseline_val_loss"] / 2
    assert result["scope"] == "fixture"
    assert result["published"] is False
    assert result["env"]["device"] == "cpu"
    assert result["git_sha"]


def test_result_records_no_timing() -> None:
    # fixture runs are dev-only: quality metrics only, never performance
    blob = (RESULTS_DIR / "fixture.json").read_text().lower()
    for word in ("tokens_per_sec", "ttft", "latency", "elapsed", "seconds"):
        assert word not in blob


def test_readme_section_is_regenerated_byte_identically() -> None:
    text = README.read_text()
    start = text.index("<!-- BEGIN GENERATED RESULTS -->")
    end = text.index("<!-- END GENERATED RESULTS -->")
    committed = text[start + len("<!-- BEGIN GENERATED RESULTS -->") : end]
    assert committed == f"\n\n{build_section()}\n\n"


def test_perplexity_matches_exponent_of_loss() -> None:
    assert perplexity(0.0) == 1.0
    assert abs(perplexity(1.0) - 2.718281828) < 1e-6
