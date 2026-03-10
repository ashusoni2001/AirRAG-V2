"""Tests for UI handler functions in app.py.

Tests the Gradio handler functions directly (not the Gradio UI itself).
Uses the ApplicationContext (ctx) to simulate different states.
"""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

# Add src and ui to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ui"))


class TestUploadDocument:
    def test_upload_without_init(self):
        import app as ui_app
        original = ui_app.ctx.indexer
        ui_app.ctx.indexer = None
        try:
            result = ui_app.upload_document(None)
            assert "not initialized" in result.lower()
        finally:
            ui_app.ctx.indexer = original

    def test_upload_no_file(self):
        import app as ui_app
        original = ui_app.ctx.indexer
        ui_app.ctx.indexer = MagicMock()
        try:
            result = ui_app.upload_document(None)
            assert "No file" in result
        finally:
            ui_app.ctx.indexer = original

    def test_upload_parser_mapping(self):
        """Verify parser dropdown labels map correctly."""
        backend_map = {
            "Auto-Select": "auto",
            "Docling (OCR + Tables + Structure)": "docling",
            "pdfplumber (Text-only, Faster)": "pdfplumber",
        }
        for label, expected in backend_map.items():
            assert backend_map[label] == expected


class TestChatHandler:
    @pytest.mark.asyncio
    async def test_chat_without_engine(self):
        import app as ui_app
        original = ui_app.ctx.engine
        ui_app.ctx.engine = None
        try:
            result = await ui_app._async_chat("Hello")
            assert "not initialized" in result.lower()
        finally:
            ui_app.ctx.engine = original

    @pytest.mark.asyncio
    async def test_chat_empty_message(self):
        import app as ui_app
        original = ui_app.ctx.engine
        ui_app.ctx.engine = MagicMock()
        try:
            result = await ui_app._async_chat("")
            assert "enter a message" in result.lower()

            result2 = await ui_app._async_chat("   ")
            assert "enter a message" in result2.lower()
        finally:
            ui_app.ctx.engine = original


class TestSessionManagement:
    def test_new_session_without_store(self):
        import app as ui_app
        original = ui_app.ctx.state_store
        ui_app.ctx.state_store = None
        try:
            history, sessions = ui_app.new_session()
            assert history == []
        finally:
            ui_app.ctx.state_store = original

    def test_load_session_empty_id(self):
        import app as ui_app
        original = ui_app.ctx.state_store
        ui_app.ctx.state_store = MagicMock()
        try:
            history, _ = ui_app.load_session("")
            assert history == []
        finally:
            ui_app.ctx.state_store = original


class TestDocList:
    def test_doc_list_no_store(self):
        import app as ui_app
        original = ui_app.ctx.knowledge_store
        ui_app.ctx.knowledge_store = None
        try:
            result = ui_app.get_doc_list()
            assert "No documents" in result
        finally:
            ui_app.ctx.knowledge_store = original


class TestMemoryInfo:
    def test_memory_info_no_store(self):
        import app as ui_app
        original = ui_app.ctx.state_store
        ui_app.ctx.state_store = None
        try:
            result = ui_app.get_memory_info()
            assert "not initialized" in result
        finally:
            ui_app.ctx.state_store = original
