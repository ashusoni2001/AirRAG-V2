"""Configuration management. TOML file -> validated dataclasses."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ── LLM Provider Configs ───────────────────────────────────────────────────


@dataclass
class OpenAIConfig:
    api_key_env: str = "OPENAI_API_KEY"
    base_url: str | None = None  # None = official OpenAI; set for vLLM/Modal/Ollama
    model: str = "gpt-4o"
    max_tokens: int = 4096
    temperature: float = 0.1

    @property
    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "")


@dataclass
class AnthropicConfig:
    api_key_env: str = "ANTHROPIC_API_KEY"
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 4096
    temperature: float = 0.1

    @property
    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "")


@dataclass
class LocalLLMConfig:
    model_path: str = ""
    n_ctx: int = 4096
    n_threads: int = 4
    n_threads_batch: int = 4
    n_gpu_layers: int = -1  # -1 = auto-detect, 0 = CPU only, 99 = all GPU
    flash_attn: bool = False
    max_gen_tokens: int = 1024
    temperature: float = 0.1
    top_p: float = 0.9


@dataclass
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    model: str = "llama3.2:1b"
    max_tokens: int = 4096
    temperature: float = 0.1
    num_ctx: int = 8192  # context window


@dataclass
class LLMConfig:
    provider: str = "openai"  # "openai" | "anthropic" | "local" | "ollama"
    timeout: float = 120.0  # seconds — max time for a single LLM call (0 = no timeout)
    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    anthropic: AnthropicConfig = field(default_factory=AnthropicConfig)
    local: LocalLLMConfig = field(default_factory=LocalLLMConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)


# ── RAG Configs (ported from OpenRAG) ──────────────────────────────────────


@dataclass
class EmbedderConfig:
    model_name: str = "BAAI/bge-m3"
    device: str = "auto"  # "auto", "cuda", "cpu", "mps"
    cache_dir: str | None = None


@dataclass
class RetrieverConfig:
    bm25_top_k: int = 50
    dense_top_k: int = 50
    rrf_k: int = 60
    rerank_top_k: int = 30
    final_top_k: int = 5
    min_relevance_score: float = 0.1


@dataclass
class RerankerConfig:
    model_name: str = "BAAI/bge-reranker-v2-m3"
    enabled: bool = True
    backend: str = "cross-encoder"  # "cross-encoder" | "flashrank"


@dataclass
class ParserConfig:
    backend: str = "auto"  # "auto" | "docling" | "pdfplumber" | "marker"
    quality: str = "standard"  # "fast" | "standard" | "full"
    # fast     — text + basic tables only, no OCR/images (fastest)
    # standard — text + tables + OCR, no image description (balanced)
    # full     — text + tables + OCR + image/chart description (slowest, best quality)


@dataclass
class ChunkConfig:
    chunk_size: int = 512  # tokens
    chunk_overlap: int = 64  # tokens
    min_chunk_length: int = 50  # tokens
    table_rows_per_chunk: int = 50


@dataclass
class QueryExpansionConfig:
    enabled: bool = True
    max_variants: int = 2
    mode: str = "keyword"  # "keyword" | "semantic" | "both"


@dataclass
class CacheConfig:
    enabled: bool = True
    similarity_threshold: float = 0.92
    max_entries: int = 10000


# ── Conversation & Memory Configs ──────────────────────────────────────────


@dataclass
class ConversationConfig:
    max_history_turns: int = 50
    summary_after_turns: int = 20
    max_agent_iterations: int = 10
    system_prompt: str = ""  # empty = use default
    generation_reserve: int = 1500  # tokens reserved for LLM generation output
    small_model_context_threshold: int = 16384  # models below this get reduced tools


@dataclass
class MemoryConfig:
    enabled: bool = True
    max_memories_per_user: int = 10000
    similarity_threshold: float = 0.85
    extraction_enabled: bool = True
    memories_in_context: int = 5
    extract_every_n_turns: int = 3  # batch extraction
    min_turn_length: int = 10  # skip trivial turns (word count)


# ── Storage Config ─────────────────────────────────────────────────────────


@dataclass
class StorageConfig:
    knowledge_db: str = "data/knowledge.db"
    state_db: str = "data/state.db"
    documents_dir: str = "data/documents"  # archive dir for original uploaded files


# ── BGE-M3 Full Capacity Config ──────────────────────────────────────────


@dataclass
class BGEM3StagesConfig:
    stage1_top_k: int = 100  # candidates from dense+sparse
    colbert_rerank: bool = True  # enable ColBERT MaxSim reranking
    colbert_top_k: int = 20  # passed to CrossEncoder
    crossencoder_rerank: bool = True  # enable CrossEncoder final reranking
    crossencoder_top_k: int = 5  # final output


@dataclass
class BGEM3Config:
    enabled: bool = False  # when False, use base pipeline
    colbert_dim: int = 128  # projection dimension (128/256/1024)
    retrieval_mode: str = "dense+sparse"  # "dense" | "sparse" | "dense+sparse"
    use_fp16: bool = True
    batch_size: int = 32
    stages: BGEM3StagesConfig = field(default_factory=BGEM3StagesConfig)


# ── Channel Configs ───────────────────────────────────────────────────────


@dataclass
class WhatsAppConfig:
    enabled: bool = False
    verify_token: str = ""  # webhook verification token (you choose this)
    access_token: str = ""  # Meta Graph API access token
    phone_number_id: str = ""  # WhatsApp Business phone number ID
    api_version: str = "v21.0"  # Meta Graph API version
    # Override from env vars (preferred over TOML for secrets)
    app_secret_env: str = "WHATSAPP_APP_SECRET"
    access_token_env: str = "WHATSAPP_ACCESS_TOKEN"
    verify_token_env: str = "WHATSAPP_VERIFY_TOKEN"
    phone_number_id_env: str = "WHATSAPP_PHONE_NUMBER_ID"

    def get_app_secret(self) -> str:
        return os.environ.get(self.app_secret_env, "")

    def get_access_token(self) -> str:
        return os.environ.get(self.access_token_env, "") or self.access_token

    def get_verify_token(self) -> str:
        return os.environ.get(self.verify_token_env, "") or self.verify_token

    def get_phone_number_id(self) -> str:
        return os.environ.get(self.phone_number_id_env, "") or self.phone_number_id


@dataclass
class TelegramConfig:
    enabled: bool = False
    bot_token: str = ""
    bot_token_env: str = "TELEGRAM_BOT_TOKEN"

    def get_bot_token(self) -> str:
        return os.environ.get(self.bot_token_env, "") or self.bot_token


# ── Top-Level Config ──────────────────────────────────────────────────────


@dataclass
class AirRAGConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)
    parser: ParserConfig = field(default_factory=ParserConfig)
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    query_expansion: QueryExpansionConfig = field(default_factory=QueryExpansionConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    conversation: ConversationConfig = field(default_factory=ConversationConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    bgem3: BGEM3Config = field(default_factory=BGEM3Config)
    whatsapp: WhatsAppConfig = field(default_factory=WhatsAppConfig)
    telegram: TelegramConfig = field(default_factory=TelegramConfig)

    @classmethod
    def from_toml(cls, path: str | Path) -> AirRAGConfig:
        """Load config from TOML file. Missing keys use defaults."""
        with open(path, "rb") as f:
            data = tomllib.load(f)

        config = cls()

        # LLM top-level
        llm_data = data.get("llm", {})
        if "provider" in llm_data:
            config.llm.provider = llm_data["provider"]
        _merge_section(config.llm.openai, llm_data.get("openai", {}))
        _merge_section(config.llm.anthropic, llm_data.get("anthropic", {}))
        _merge_section(config.llm.local, llm_data.get("local", {}))
        _merge_section(config.llm.ollama, llm_data.get("ollama", {}))

        # Flat sections
        _merge_section(config.embedder, data.get("embedder", {}))
        _merge_section(config.retriever, data.get("retriever", {}))
        _merge_section(config.reranker, data.get("reranker", {}))
        _merge_section(config.parser, data.get("parser", {}))
        _merge_section(config.chunk, data.get("chunk", {}))
        _merge_section(config.query_expansion, data.get("query_expansion", {}))
        _merge_section(config.cache, data.get("cache", {}))
        _merge_section(config.conversation, data.get("conversation", {}))
        _merge_section(config.memory, data.get("memory", {}))

        # BGEM3 (with nested stages)
        bgem3_data = data.get("bgem3", {})
        stages_data = bgem3_data.pop("stages", {})
        _merge_section(config.bgem3, bgem3_data)
        _merge_section(config.bgem3.stages, stages_data)
        _merge_section(config.storage, data.get("storage", {}))

        # Channel configs
        _merge_section(config.whatsapp, data.get("whatsapp", {}))
        _merge_section(config.telegram, data.get("telegram", {}))

        return config

    @classmethod
    def default(cls) -> AirRAGConfig:
        return cls()

    def validate(self) -> list[str]:
        """Validate config invariants. Returns list of error messages (empty = valid)."""
        errors = []

        # Retriever invariants
        r = self.retriever
        if r.rerank_top_k < r.final_top_k:
            errors.append(
                f"retriever.rerank_top_k ({r.rerank_top_k}) must be >= "
                f"retriever.final_top_k ({r.final_top_k})"
            )
        if r.bm25_top_k <= 0:
            errors.append(f"retriever.bm25_top_k must be > 0, got {r.bm25_top_k}")
        if r.dense_top_k <= 0:
            errors.append(f"retriever.dense_top_k must be > 0, got {r.dense_top_k}")
        if not 0 <= r.min_relevance_score <= 1:
            errors.append(
                f"retriever.min_relevance_score must be in [0, 1], got {r.min_relevance_score}"
            )

        # Chunk invariants
        c = self.chunk
        if c.chunk_overlap >= c.chunk_size:
            errors.append(
                f"chunk.chunk_overlap ({c.chunk_overlap}) must be < "
                f"chunk.chunk_size ({c.chunk_size})"
            )
        if c.chunk_size <= 0:
            errors.append(f"chunk.chunk_size must be > 0, got {c.chunk_size}")

        # LLM invariants
        if self.llm.provider not in ("openai", "anthropic", "local", "ollama"):
            errors.append(f"llm.provider must be openai|anthropic|local|ollama, got '{self.llm.provider}'")
        if self.llm.timeout < 0:
            errors.append(f"llm.timeout must be >= 0, got {self.llm.timeout}")

        # Parser invariants
        if self.parser.backend not in ("auto", "docling", "pdfplumber", "marker"):
            errors.append(f"parser.backend must be auto|docling|pdfplumber|marker, got '{self.parser.backend}'")
        if self.parser.quality not in ("fast", "standard", "full"):
            errors.append(f"parser.quality must be fast|standard|full, got '{self.parser.quality}'")

        # Conversation invariants
        if self.conversation.max_agent_iterations < 1:
            errors.append(f"conversation.max_agent_iterations must be >= 1, got {self.conversation.max_agent_iterations}")

        # BGEM3 invariants
        if self.bgem3.enabled:
            if self.bgem3.retrieval_mode not in ("dense", "sparse", "dense+sparse"):
                errors.append(
                    f"bgem3.retrieval_mode must be dense|sparse|dense+sparse, "
                    f"got '{self.bgem3.retrieval_mode}'"
                )
            if self.bgem3.colbert_dim not in (128, 256, 512, 1024):
                errors.append(
                    f"bgem3.colbert_dim must be 128|256|512|1024, "
                    f"got {self.bgem3.colbert_dim}"
                )
            s = self.bgem3.stages
            if s.colbert_top_k > s.stage1_top_k:
                errors.append(
                    f"bgem3.stages.colbert_top_k ({s.colbert_top_k}) must be <= "
                    f"bgem3.stages.stage1_top_k ({s.stage1_top_k})"
                )

        return errors


def _merge_section(target: object, data: dict[str, Any]) -> None:
    """Merge dict values into a dataclass, ignoring unknown keys."""
    for key, value in data.items():
        if hasattr(target, key):
            setattr(target, key, value)
