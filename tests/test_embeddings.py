"""Tests for memory_tree.utils.embeddings — LocalEmbedder and serialization."""

import struct
from unittest.mock import patch, MagicMock, PropertyMock

import pytest

from memory_tree.utils.embeddings import (
    LocalEmbedder,
    get_embedder,
    serialize_embedding,
    deserialize_embedding,
    is_available,
)


class TestLocalEmbedder:
    """Tests for LocalEmbedder — offline embedding via llama.cpp."""

    def test_missing_binary(self):
        """LocalEmbedder handles missing binary gracefully."""
        embedder = LocalEmbedder()
        # No probing needed — _probe will find nothing
        assert embedder.is_available() is False
        assert embedder.embed_text("test") is None
        assert embedder.embed_batch(["test"]) is None
        assert embedder.embed_query("test") is None

    def test_missing_model(self):
        """LocalEmbedder handles missing model file gracefully."""
        embedder = LocalEmbedder()
        # Without any .gguf file, is_available() returns False
        assert embedder.is_available() is False
        assert embedder.embed_text("hello") is None

    def test_get_embedder_fallback_to_api_when_local_unavailable(self):
        """get_embedder() falls back to API embedder when local unavailable."""
        embedder = get_embedder()
        # In test env, no local binary and likely no API key
        if is_available():
            # API key is configured — should get _APIEmbedder
            assert embedder is not None
            assert embedder.is_available() is True
        else:
            # No API key either — should return None
            assert embedder is None

    def test_get_embedder_not_none_when_api_available(self):
        """get_embedder() returns an embedder when API key is present."""
        with patch("memory_tree.utils.embeddings.is_available", return_value=True):
            embedder = get_embedder()
            # No local available, should return _APIEmbedder
            assert embedder is not None
            assert embedder.is_available() is True

    @patch("memory_tree.utils.embeddings.LocalEmbedder._probe")
    def test_embed_text_with_subprocess(self, mock_probe):
        """LocalEmbedder calls subprocess when binary and model found."""
        embedder = LocalEmbedder()
        embedder._binary = "/usr/local/bin/llama-embedding"
        embedder._model = "/usr/local/share/models/nomic-embed-text-v1.5.f16.gguf"

        mock_vec = [0.1, 0.2, 0.3, 0.4]

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout=str(mock_vec),
                stderr="",
            )
            result = embedder.embed_text("hello world")
            assert result == mock_vec
            mock_run.assert_called_once()
            args = mock_run.call_args[0][0]
            assert args[0] == embedder._binary
            assert args[2] == embedder._model

    @patch("memory_tree.utils.embeddings.LocalEmbedder._probe")
    def test_embed_text_subprocess_failure(self, mock_probe):
        """LocalEmbedder returns None on subprocess failure."""
        embedder = LocalEmbedder()
        embedder._binary = "/usr/local/bin/llama-embedding"
        embedder._model = "/usr/local/share/models/nomic-embed-text-v1.5.f16.gguf"

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1,
                stdout="",
                stderr="error",
            )
            result = embedder.embed_text("hello")
            assert result is None

    @patch("memory_tree.utils.embeddings.LocalEmbedder._probe")
    def test_embed_text_parses_json_array(self, mock_probe):
        """LocalEmbedder parses JSON array output."""
        embedder = LocalEmbedder()
        embedder._binary = "/usr/local/bin/llama-embedding"
        embedder._model = "/usr/local/share/models/nomic-embed-text-v1.5.f16.gguf"

        import json
        expected = [0.1, 0.2, 0.3, 0.4, 0.5]

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout=json.dumps(expected),
                stderr="",
            )
            result = embedder.embed_text("test")
            assert result == expected

    @patch("memory_tree.utils.embeddings.LocalEmbedder._probe")
    def test_embed_text_parses_json_object(self, mock_probe):
        """LocalEmbedder parses {'embedding': [...]} output."""
        embedder = LocalEmbedder()
        embedder._binary = "/usr/local/bin/llama-embedding"
        embedder._model = "/usr/local/share/models/nomic-embed-text-v1.5.f16.gguf"

        import json
        expected = [0.1, 0.2, 0.3]

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout=json.dumps({"embedding": expected}),
                stderr="",
            )
            result = embedder.embed_text("test")
            assert result == expected


class TestEmbeddingSerialization:
    """Tests for embedding serialization roundtrip."""

    def test_serialize_768_dims(self):
        """Serialize and deserialize a 768-dim embedding."""
        vec = [i / 1000.0 for i in range(768)]
        blob = serialize_embedding(vec)
        assert isinstance(blob, bytes)
        assert len(blob) == 768 * 4  # 4 bytes per float
        restored = deserialize_embedding(blob)
        assert len(restored) == 768
        # Check values roundtrip correctly
        for a, b in zip(vec[:10], restored[:10]):
            assert abs(a - b) < 1e-6

    def test_serialize_1536_dims(self):
        """Serialize and deserialize a 1536-dim embedding (API compat)."""
        vec = [i / 10000.0 for i in range(1536)]
        blob = serialize_embedding(vec)
        assert isinstance(blob, bytes)
        assert len(blob) == 1536 * 4
        restored = deserialize_embedding(blob)
        assert len(restored) == 1536
        for a, b in zip(vec[:10], restored[:10]):
            assert abs(a - b) < 1e-6

    def test_serialize_empty_vector(self):
        """Serialize and deserialize an empty vector."""
        blob = serialize_embedding([])
        assert blob == b""
        restored = deserialize_embedding(b"")
        assert restored == []

    def test_roundtrip_preserves_values(self):
        """Full roundtrip preserves all float values."""
        vec = [0.5, -0.3, 0.0, 1.0, -1.0, 3.14159, -2.71828]
        blob = serialize_embedding(vec)
        restored = deserialize_embedding(blob)
        assert len(restored) == len(vec)
        for a, b in zip(vec, restored):
            assert abs(a - b) < 1e-6
