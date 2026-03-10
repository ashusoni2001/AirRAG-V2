"""Tests for configuration loading."""

import tempfile
from pathlib import Path

import pytest

from airrag.config import AirRAGConfig


class TestConfigDefaults:
    def test_default_config_has_all_sections(self):
        cfg = AirRAGConfig.default()
        assert cfg.llm.provider == "openai"
        assert cfg.embedder.model_name == "BAAI/bge-m3"
        assert cfg.retriever.final_top_k == 5
        assert cfg.reranker.enabled is True
        assert cfg.parser.backend == "auto"
        assert cfg.chunk.chunk_size == 512
        assert cfg.conversation.max_agent_iterations == 10
        assert cfg.memory.enabled is True
        assert cfg.cache.enabled is True
        assert cfg.storage.knowledge_db == "data/knowledge.db"

    def test_default_ollama_config(self):
        cfg = AirRAGConfig.default()
        assert cfg.llm.ollama.base_url == "http://localhost:11434"
        assert cfg.llm.ollama.model == "llama3.2:1b"
        assert cfg.llm.ollama.num_ctx == 8192


class TestConfigFromToml:
    def test_load_valid_toml(self, tmp_path):
        toml_content = b"""
[llm]
provider = "ollama"

[llm.ollama]
model = "custom-model"
num_ctx = 4096

[embedder]
model_name = "custom/model"

[parser]
backend = "pdfplumber"
"""
        toml_file = tmp_path / "test.toml"
        toml_file.write_bytes(toml_content)

        cfg = AirRAGConfig.from_toml(toml_file)
        assert cfg.llm.provider == "ollama"
        assert cfg.llm.ollama.model == "custom-model"
        assert cfg.llm.ollama.num_ctx == 4096
        assert cfg.embedder.model_name == "custom/model"
        assert cfg.parser.backend == "pdfplumber"

    def test_toml_missing_sections_use_defaults(self, tmp_path):
        toml_file = tmp_path / "minimal.toml"
        toml_file.write_bytes(b"[llm]\nprovider = 'anthropic'\n")
        cfg = AirRAGConfig.from_toml(toml_file)
        assert cfg.llm.provider == "anthropic"
        # Other sections should use defaults
        assert cfg.retriever.final_top_k == 5
        assert cfg.memory.enabled is True

    def test_toml_unknown_keys_ignored(self, tmp_path):
        toml_file = tmp_path / "extra.toml"
        toml_file.write_bytes(b"""
[llm]
provider = "openai"
nonexistent_key = "ignored"

[embedder]
model_name = "test"
fake_param = 999
""")
        cfg = AirRAGConfig.from_toml(toml_file)
        assert cfg.llm.provider == "openai"
        assert cfg.embedder.model_name == "test"
        assert not hasattr(cfg.embedder, "fake_param")

    def test_toml_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            AirRAGConfig.from_toml("/nonexistent/path.toml")

    def test_empty_toml_uses_all_defaults(self, tmp_path):
        toml_file = tmp_path / "empty.toml"
        toml_file.write_bytes(b"")
        cfg = AirRAGConfig.from_toml(toml_file)
        assert cfg.llm.provider == "openai"
        assert cfg.embedder.model_name == "BAAI/bge-m3"

    def test_toml_overrides_python_defaults(self, tmp_path):
        """Verify TOML values win over Python dataclass defaults."""
        toml_file = tmp_path / "override.toml"
        toml_file.write_bytes(b"""
[llm.ollama]
model = "llama3.1"
""")
        cfg = AirRAGConfig.from_toml(toml_file)
        # TOML should override the Python default of "qwen3.5:4b"
        assert cfg.llm.ollama.model == "llama3.1"
