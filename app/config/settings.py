"""Application configuration.

All environment access is centralised here. Nothing else in the codebase reads
``os.environ`` directly, so the set of tunables is auditable in one place.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- SIE -------------------------------------------------------------
    sie_api_key: str = ""
    sie_base_url: str = "https://api.superlinked.com"
    sie_timeout_s: float = 60.0

    sie_model_classifier: str = "fastino/GLiNER2.5-Decide"
    sie_model_extractor: str = "gliner2-large-v1"
    sie_model_embedding: str = "Qwen/Qwen3-Embedding-4B"
    sie_model_reranker: str = "Qwen/Qwen3-Reranker-4B"
    sie_model_redactor: str = "pii-redact"

    # --- Frontier model --------------------------------------------------
    frontier_api_key: str = ""
    frontier_provider: Literal["anthropic", "openai"] = "anthropic"
    frontier_model: str = ""
    frontier_base_url: str = ""
    frontier_timeout_s: float = 120.0
    # SIE's OpenAI-compatible gateway defaults to a 1024-token completion cap,
    # which truncates structured debate turns. An explicit cap is honoured by
    # every supported provider; reasoning models also count internal thinking
    # tokens against this budget, so leave plenty of headroom.
    frontier_max_tokens: int = 16384

    # --- Tool layer ------------------------------------------------------
    # The tool layer has no API key of its own, so its mode is explicit.
    warptrace_tools: Literal["live", "fixture"] = "fixture"

    # Optional external MCP server. Empty means "no external tools"; a configured
    # server that cannot be reached is a hard error, never a silent degradation.
    # The value is a Python module launched as ``python -m <module>``.
    warptrace_mcp_server: str = ""
    warptrace_mcp_agents: str = "code_specialist"
    warptrace_mcp_tools: str = "read_repository_file,list_repository_files,repository_summary"
    warptrace_mcp_timeout_s: float = 30.0

    # --- Paths -----------------------------------------------------------
    repository_root: Path = PROJECT_ROOT / "fixtures" / "repo"
    artifact_root: Path = PROJECT_ROOT / "artifacts"
    fixture_root: Path = PROJECT_ROOT / "fixtures"
    db_path: Path = PROJECT_ROOT / "artifacts" / "warptrace.sqlite3"
    # The incident corpus has its own database: checkpoint state and historical
    # retrieval have different lifecycles and must not share a schema. The
    # default is derived from artifact_root so a test run never reads or writes
    # the repository's long-lived corpus.
    history_index_path: Path | None = None
    # Optional override for the historical run corpus. The default keeps the
    # checked-in fixture corpus, so a clone is usable without extra setup.
    historical_log_dir: Path | None = None
    # SQL database storing per-run profiling traces (nsys/ncu), benchmark
    # metrics, and before-vs-after patch comparisons.
    profile_db_path: Path | None = None

    # --- Nsight profiling (nsys / ncu) -----------------------------------
    enable_nsight_profiling: bool = True
    nsys_path: str = ""
    ncu_path: str = ""
    nsight_timeout_s: float = 30.0

    # --- Log intelligence ------------------------------------------------
    log_max_files: int = 24
    log_max_file_bytes: int = 1_000_000
    log_max_total_bytes: int = 4_000_000
    log_burst_max_lines: int = 200
    log_burst_max_gap_s: float = 5.0
    log_max_bursts: int = 200
    log_group_max_groups: int = 500
    log_group_extraction_limit: int = 5
    historical_retrieval_limit: int = 3

    # --- Budgets ---------------------------------------------------------
    max_repair_attempts: int = 2
    max_investigation_tool_steps: int = 8
    max_debate_rounds: int = 2
    max_specialist_calls: int = 9
    max_forged_tools: int = 2
    max_tool_attempts: int = 2
    max_experiments: int = 3
    max_benchmark_steps: int = 20
    max_mcp_calls: int = 20
    max_generated_tool_calls: int = 20
    toolforge_timeout_s: float = 5.0
    toolforge_max_expression_depth: int = 8

    # --- Verification ----------------------------------------------------
    performance_noise_sigma: float = 2.0
    performance_min_improvement: float = 0.05
    performance_repeats: int = 3
    performance_warmup_steps: int = 1
    quality_regression_tolerance: float = 0.02
    correctness_tolerance: float = 1e-5
    verifier_timeout_s: float = 180.0
    approval_required: bool = True

    @field_validator("repository_root", "artifact_root", "fixture_root", "db_path", mode="after")
    @classmethod
    def _resolve(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @field_validator("history_index_path", "historical_log_dir", "profile_db_path", mode="after")
    @classmethod
    def _resolve_optional(cls, value: Path | None) -> Path | None:
        if value is None:
            return None
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @model_validator(mode="after")
    def _derive_paths(self) -> Settings:
        if self.history_index_path is None:
            self.history_index_path = self.artifact_root / "history" / "incidents.sqlite3"
        if self.profile_db_path is None:
            self.profile_db_path = self.artifact_root / "profiles.sqlite3"
        return self

    @property
    def fixtures_sie(self) -> Path:
        return self.fixture_root / "sie"

    @property
    def fixtures_llm(self) -> Path:
        return self.fixture_root / "llm"

    @property
    def fixtures_runs(self) -> Path:
        return self.fixture_root / "runs"

    @property
    def historical_logs_root(self) -> Path:
        return self.historical_log_dir or self.fixture_root / "history" / "runs"

    @property
    def history_index_db(self) -> Path:
        """The resolved history database path.

        ``history_index_path`` is optional so a test can derive it from its own
        artifact root; the model validator always fills it before use.
        """
        assert self.history_index_path is not None
        return self.history_index_path

    @property
    def profile_db(self) -> Path:
        """The resolved SQLite database path for profiling & run comparisons."""
        assert self.profile_db_path is not None
        return self.profile_db_path

    def ensure_dirs(self) -> None:
        for path in (self.artifact_root, self.fixtures_sie, self.fixtures_llm, self.fixtures_runs):
            path.mkdir(parents=True, exist_ok=True)
        if self.history_index_path is not None:
            self.history_index_path.parent.mkdir(parents=True, exist_ok=True)
        if self.profile_db_path is not None:
            self.profile_db_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
