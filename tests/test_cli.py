"""Tests for cli.py — Typer CLI commands."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

import coarse
from coarse.cli import app
from coarse.config import CoarseConfig
from coarse.types import DetailedComment, OverviewFeedback, OverviewIssue, Review

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

runner = CliRunner()


def _make_review() -> Review:
    return Review(
        title="Test Paper",
        domain="social_sciences/economics",
        taxonomy="academic/research_paper",
        date="03/03/2026",
        overall_feedback=OverviewFeedback(
            issues=[OverviewIssue(title=f"Issue {i}", body=f"Body {i}.") for i in range(1, 5)]
        ),
        detailed_comments=[
            DetailedComment(
                number=1,
                title="Comment 1",
                quote="Some verbatim quote from the paper text.",
                feedback="Feedback.",
            )
        ],
    )


class _FakeLLMClient:
    """Minimal stand-in for LLMClient exposing the cost/token counters the CLI reads."""

    def __init__(
        self,
        cost_usd: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: int = 0,
    ) -> None:
        self.cost_usd = cost_usd
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.total_tokens = total_tokens


def _fake_review_paper(pdf_path, model=None, skip_cost_gate=False, config=None):
    from coarse.types import PaperText

    return (
        _make_review(),
        "# Test Paper\n",
        PaperText(full_markdown="", token_estimate=0),
        _FakeLLMClient(),
    )


# ---------------------------------------------------------------------------
# test_review_command_invokes_pipeline
# ---------------------------------------------------------------------------


def test_review_command_invokes_pipeline(tmp_path):
    """review command calls pipeline.review_paper and writes output file."""
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")

    with (
        patch("coarse.cli.resolve_api_key", return_value="sk-test"),
        patch("coarse.cli.load_config", return_value=CoarseConfig()),
        patch("coarse.cli.review_paper_with_client", _fake_review_paper),
    ):
        result = runner.invoke(app, ["review", str(pdf), "--yes"])

    assert result.exit_code == 0, result.output


# ---------------------------------------------------------------------------
# test_review_command_default_output_path
# ---------------------------------------------------------------------------


def test_review_command_default_output_path(tmp_path, monkeypatch):
    """Output file defaults to <pdf_stem>_review.md in cwd."""
    monkeypatch.chdir(tmp_path)
    pdf = tmp_path / "myresearch.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")

    with (
        patch("coarse.cli.resolve_api_key", return_value="sk-test"),
        patch("coarse.cli.load_config", return_value=CoarseConfig()),
        patch("coarse.cli.review_paper_with_client", _fake_review_paper),
    ):
        result = runner.invoke(app, ["review", str(pdf), "--yes"])

    assert result.exit_code == 0, result.output
    expected = tmp_path / "myresearch_review.md"
    assert expected.exists()


# ---------------------------------------------------------------------------
# test_review_command_custom_output_path
# ---------------------------------------------------------------------------


def test_review_command_custom_output_path(tmp_path):
    """--output writes to specified path."""
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    out = tmp_path / "out.md"

    def fake(pdf_path, model=None, skip_cost_gate=False, config=None):
        from coarse.types import PaperText

        return (
            _make_review(),
            "# Custom Output\n",
            PaperText(full_markdown="", token_estimate=0),
            _FakeLLMClient(),
        )

    with (
        patch("coarse.cli.resolve_api_key", return_value="sk-test"),
        patch("coarse.cli.load_config", return_value=CoarseConfig()),
        patch("coarse.cli.review_paper_with_client", fake),
    ):
        result = runner.invoke(app, ["review", str(pdf), "--output", str(out), "--yes"])

    assert result.exit_code == 0, result.output
    assert out.exists()
    assert out.read_text() == "# Custom Output\n"


# ---------------------------------------------------------------------------
# test_review_yes_flag_skips_cost_gate
# ---------------------------------------------------------------------------


def test_review_yes_flag_skips_cost_gate(tmp_path):
    """--yes passes skip_cost_gate=True to review_paper."""
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")

    captured: dict = {}

    def fake(pdf_path, model=None, skip_cost_gate=False, config=None):
        captured["skip_cost_gate"] = skip_cost_gate
        from coarse.types import PaperText

        return (
            _make_review(),
            "# Test\n",
            PaperText(full_markdown="", token_estimate=0),
            _FakeLLMClient(),
        )

    with (
        patch("coarse.cli.resolve_api_key", return_value="sk-test"),
        patch("coarse.cli.load_config", return_value=CoarseConfig()),
        patch("coarse.cli.review_paper_with_client", fake),
    ):
        result = runner.invoke(app, ["review", str(pdf), "--yes"])

    assert result.exit_code == 0, result.output
    assert captured.get("skip_cost_gate") is True


# ---------------------------------------------------------------------------
# test_review_missing_api_key_triggers_setup
# ---------------------------------------------------------------------------


def test_review_missing_api_key_triggers_setup(tmp_path, monkeypatch):
    """When no API key found and not a TTY, exit with code 1 and clear error."""
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")

    monkeypatch.setattr("sys.stdin", MagicMock(isatty=lambda: False))

    with (
        patch("coarse.cli.resolve_api_key", return_value=None),
        patch("coarse.cli.load_config", return_value=CoarseConfig()),
    ):
        result = runner.invoke(app, ["review", str(pdf), "--yes"])

    assert result.exit_code != 0


# ---------------------------------------------------------------------------
# test_setup_command_writes_config
# ---------------------------------------------------------------------------


def test_setup_command_writes_config(tmp_path, monkeypatch):
    """setup command saves config with user-provided values."""
    saved: list[CoarseConfig] = []

    def fake_save_config(cfg):
        saved.append(cfg)

    with (
        patch("coarse.cli.load_config", return_value=CoarseConfig()),
        patch("coarse.cli.save_config", fake_save_config),
    ):
        from coarse.config import PROVIDER_ENV_VARS

        inputs = ["openai/gpt-4o"] + [""] * len(PROVIDER_ENV_VARS)
        result = runner.invoke(app, ["setup"], input="\n".join(inputs) + "\n")

    assert result.exit_code == 0, result.output
    assert len(saved) == 1
    assert saved[0].default_model == "openai/gpt-4o"


# ---------------------------------------------------------------------------
# test_setup_skips_keys_already_in_env
# ---------------------------------------------------------------------------


def test_setup_skips_keys_already_in_env(tmp_path, monkeypatch):
    """setup skips prompting for keys already set in environment."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-already-set")
    monkeypatch.setattr("sys.stdin", MagicMock(isatty=lambda: True))

    prompts_asked: list[str] = []

    def fake_prompt(text, **kwargs):
        prompts_asked.append(text)
        return kwargs.get("default", "")

    saved: list[CoarseConfig] = []

    def fake_save_config(cfg):
        saved.append(cfg)

    with (
        patch("coarse.cli.load_config", return_value=CoarseConfig()),
        patch("coarse.cli.save_config", fake_save_config),
        patch("typer.prompt", fake_prompt),
    ):
        runner.invoke(app, ["setup"])

    assert not any("OPENAI_API_KEY" in p for p in prompts_asked)


# ---------------------------------------------------------------------------
# test_main_module_entrypoint
# ---------------------------------------------------------------------------


def test_main_module_entrypoint():
    """--help via app() works (smoke test for __main__ entry point)."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "coarse" in result.output.lower() or "review" in result.output.lower()


def test_version_flag_prints_version():
    """Global --version prints package version and exits cleanly."""
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert coarse.__version__ in result.output


# ---------------------------------------------------------------------------
# test_init_exports
# ---------------------------------------------------------------------------


def test_init_exports():
    """coarse package exports review_paper callable and __version__."""
    import tomllib

    import coarse

    assert callable(coarse.review_paper)
    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    with open(pyproject, "rb") as f:
        expected_version = tomllib.load(f)["project"]["version"]
    assert coarse.__version__ == expected_version


# ---------------------------------------------------------------------------
# test_review_nonexistent_pdf
# ---------------------------------------------------------------------------


def test_review_nonexistent_pdf():
    """Invoking review with a nonexistent PDF exits with non-zero code."""
    result = runner.invoke(app, ["review", "/nonexistent/path/paper.pdf"])
    assert result.exit_code != 0


def test_review_interactive_path_does_not_enter_status(tmp_path):
    """Interactive runs leave the cost prompt unobscured by Rich Status."""
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")

    entered: list[bool] = []

    class _FakeStatus:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            entered.append(True)
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    with (
        patch("coarse.cli.Status", _FakeStatus),
        patch("coarse.cli.resolve_api_key", return_value="sk-test"),
        patch("coarse.cli.load_config", return_value=CoarseConfig()),
        patch("coarse.cli.review_paper_with_client", _fake_review_paper),
    ):
        result = runner.invoke(app, ["review", str(pdf)])

    assert result.exit_code == 0, result.output
    assert entered == []


def test_review_yes_path_enters_status(tmp_path):
    """Non-interactive --yes runs keep the Rich status spinner."""
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")

    entered: list[bool] = []

    class _FakeStatus:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            entered.append(True)
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    with (
        patch("coarse.cli.Status", _FakeStatus),
        patch("coarse.cli.resolve_api_key", return_value="sk-test"),
        patch("coarse.cli.load_config", return_value=CoarseConfig()),
        patch("coarse.cli.review_paper_with_client", _fake_review_paper),
    ):
        result = runner.invoke(app, ["review", str(pdf), "--yes"])

    assert result.exit_code == 0, result.output
    assert entered == [True]


# ---------------------------------------------------------------------------
# test_review_eval_flag_saves_quality_report
# ---------------------------------------------------------------------------


def test_review_eval_flag_saves_quality_report(tmp_path):
    """--eval runs quality evaluation and writes a quality report file."""
    from coarse.quality import DimensionScore, QualityReport

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    ref = tmp_path / "reference.md"
    ref.write_text("# Reference Review\n\nSome reference content.", encoding="utf-8")

    mock_report = QualityReport(
        overall_score=4.0,
        dimensions=[DimensionScore(dimension="coverage", score=4.0, reasoning="Good.")],
        strengths=["S1"],
        weaknesses=["W1"],
    )

    written_paths: list = []

    def fake_save(report, output_path, reference_path, model, mode):
        written_paths.append(output_path)
        output_path.write_text("# Quality Evaluation\n", encoding="utf-8")

    with (
        patch("coarse.cli.resolve_api_key", return_value="sk-test"),
        patch("coarse.cli.load_config", return_value=CoarseConfig()),
        patch("coarse.cli.review_paper_with_client", _fake_review_paper),
        patch("coarse.quality.evaluate_review", return_value=mock_report),
        patch("coarse.quality.save_quality_report", fake_save),
    ):
        result = runner.invoke(app, ["review", str(pdf), "--yes", "--eval", str(ref)])

    assert result.exit_code == 0, result.output
    assert len(written_paths) == 1
    assert "quality" in written_paths[0].name


# ---------------------------------------------------------------------------
# install-skills version sentinel
# ---------------------------------------------------------------------------


def test_install_skills_writes_version_sentinel(tmp_path: Path, monkeypatch) -> None:
    """install-skills writes a ``.coarse-version`` sentinel file next
    to the SKILL.md so a future invocation can detect version drift."""
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    result = runner.invoke(app, ["install-skills", "--all", "--force"])

    assert result.exit_code == 0, result.output
    # All three hosts get a sentinel file with the current version.
    for host_dir in ("claude", "codex", "gemini"):
        dest = fake_home / f".{host_dir}/skills/coarse-review"
        sentinel = dest / ".coarse-version"
        assert sentinel.exists(), f"missing sentinel for {host_dir}: {sentinel}"
        assert sentinel.read_text(encoding="utf-8").strip() == coarse.__version__


def test_install_skills_logs_version_replacement(tmp_path: Path, monkeypatch) -> None:
    """A second install with a different __version__ logs a
    'replaced X → Y' notice so users know their skill bundle changed."""
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    # Pre-seed each skill dir with a sentinel from a fake older version.
    for host_dir in (".claude", ".codex", ".gemini"):
        skill_dir = fake_home / f"{host_dir}/skills/coarse-review"
        skill_dir.mkdir(parents=True)
        (skill_dir / ".coarse-version").write_text("0.0.1-fake-old", encoding="utf-8")
        # Also drop a stale SKILL.md so the "identical file" fast-path
        # doesn't trigger — we want the replacement branch.
        (skill_dir / "SKILL.md").write_text("stale content", encoding="utf-8")

    result = runner.invoke(app, ["install-skills", "--all", "--force"])

    assert result.exit_code == 0, result.output
    assert "replaced 0.0.1-fake-old" in result.output
    # All sentinels updated to the current version.
    for host_dir in (".claude", ".codex", ".gemini"):
        sentinel = fake_home / f"{host_dir}/skills/coarse-review/.coarse-version"
        assert sentinel.read_text(encoding="utf-8").strip() == coarse.__version__


def test_install_skills_no_replacement_notice_on_first_install(tmp_path: Path, monkeypatch) -> None:
    """A fresh install with no prior sentinel shouldn't print
    'replaced X → Y'."""
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    result = runner.invoke(app, ["install-skills", "--all", "--force"])

    assert result.exit_code == 0, result.output
    assert "replaced" not in result.output


# ---------------------------------------------------------------------------
# test_review_metrics_json_flag_writes_metrics
# ---------------------------------------------------------------------------


def test_review_metrics_json_flag_writes_metrics(tmp_path):
    """--metrics-json writes cost/token/timing metrics to the given path."""
    import json

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    metrics_path = tmp_path / "metrics" / "run.json"  # also verify parent is created

    def fake(pdf_path, model=None, skip_cost_gate=False, config=None):
        from coarse.types import PaperText

        return (
            _make_review(),
            "# Test\n",
            PaperText(full_markdown="hello world", token_estimate=3),
            _FakeLLMClient(
                cost_usd=0.4567,
                input_tokens=1234,
                output_tokens=567,
                total_tokens=1801,
            ),
        )

    with (
        patch("coarse.cli.resolve_api_key", return_value="sk-test"),
        patch("coarse.cli.load_config", return_value=CoarseConfig()),
        patch("coarse.cli.review_paper_with_client", fake),
    ):
        result = runner.invoke(
            app,
            ["review", str(pdf), "--yes", "--metrics-json", str(metrics_path)],
        )

    assert result.exit_code == 0, result.output
    assert metrics_path.exists()

    m = json.loads(metrics_path.read_text())
    assert m["cost_usd"] == 0.4567
    assert m["input_tokens"] == 1234
    assert m["output_tokens"] == 567
    assert m["total_tokens"] == 1801
    assert m["paper_text_chars"] == len("hello world")
    assert m["paper_text_token_estimate"] == 3
    assert isinstance(m["wall_seconds"], (int, float)) and m["wall_seconds"] >= 0
    assert m["coarse_version"] == coarse.__version__
    assert "timestamp_utc" in m
    assert "model" in m
