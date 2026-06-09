"""
Unit tests for config.py - GlobalConfig, token cache, and async config functions.
"""
import json
import asyncio
import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

# We need to reset the global config state between tests
import config as config_module
from config import GlobalConfig, _load_token_cache, _save_token_cache


class TestGlobalConfig:
    """Tests for GlobalConfig dataclass."""

    def test_default_values(self):
        cfg = GlobalConfig(
            refresh_token="rt",
            client_id="cid",
            client_secret="csec",
        )
        assert cfg.api_endpoint == "https://q.us-east-1.amazonaws.com/"
        assert cfg.token_endpoint == "https://oidc.us-east-1.amazonaws.com/token"
        assert cfg.port == 8080
        assert cfg.access_token is None
        assert cfg.token_expires_at is None
        assert cfg.zero_input_token_models == ["haiku"]

    def test_is_token_expired_no_token(self):
        cfg = GlobalConfig(refresh_token="r", client_id="c", client_secret="s")
        assert cfg.is_token_expired() is True

    def test_is_token_expired_no_expires_at(self):
        cfg = GlobalConfig(
            refresh_token="r", client_id="c", client_secret="s",
            access_token="tok"
        )
        assert cfg.is_token_expired() is True

    def test_is_token_expired_future(self):
        cfg = GlobalConfig(
            refresh_token="r", client_id="c", client_secret="s",
            access_token="tok",
            token_expires_at=datetime.now() + timedelta(minutes=30)
        )
        assert cfg.is_token_expired() is False

    def test_is_token_expired_within_5_minutes(self):
        cfg = GlobalConfig(
            refresh_token="r", client_id="c", client_secret="s",
            access_token="tok",
            token_expires_at=datetime.now() + timedelta(minutes=3)
        )
        # Should be considered expired since it's within the 5-minute window
        assert cfg.is_token_expired() is True

    def test_is_token_expired_past(self):
        cfg = GlobalConfig(
            refresh_token="r", client_id="c", client_secret="s",
            access_token="tok",
            token_expires_at=datetime.now() - timedelta(minutes=10)
        )
        assert cfg.is_token_expired() is True


class TestTokenCache:
    """Tests for _load_token_cache and _save_token_cache."""

    def test_load_nonexistent_cache(self, tmp_path):
        with patch.object(config_module, 'TOKEN_CACHE_FILE', tmp_path / "no_such_file.json"):
            result = _load_token_cache()
            assert result is None

    def test_save_and_load_cache(self, tmp_path):
        cache_file = tmp_path / "token_cache.json"
        with patch.object(config_module, 'TOKEN_CACHE_FILE', cache_file):
            expires = datetime.now() + timedelta(hours=1)
            _save_token_cache("access_tok", "refresh_tok", expires)

            # Verify file was created
            assert cache_file.exists()

            # Load and verify
            result = _load_token_cache()
            assert result is not None
            assert result['access_token'] == "access_tok"
            assert result['refresh_token'] == "refresh_tok"
            assert 'expires_at' in result

    def test_load_expired_cache(self, tmp_path):
        cache_file = tmp_path / "token_cache.json"
        with patch.object(config_module, 'TOKEN_CACHE_FILE', cache_file):
            # Save with past expiry
            expired = datetime.now() - timedelta(hours=1)
            _save_token_cache("old_token", "old_refresh", expired)

            result = _load_token_cache()
            assert result is None

    def test_load_corrupt_cache(self, tmp_path):
        cache_file = tmp_path / "token_cache.json"
        cache_file.write_text("not valid json{{{")
        with patch.object(config_module, 'TOKEN_CACHE_FILE', cache_file):
            result = _load_token_cache()
            assert result is None


class TestReadGlobalConfig:
    """Tests for read_global_config async function."""

    def setup_method(self):
        # Reset global state
        config_module._global_config = None

    @pytest.mark.asyncio
    async def test_read_config_from_env(self, tmp_path):
        config_module._global_config = None
        config_module._config_lock = asyncio.Lock()
        cache_file = tmp_path / "no_cache.json"

        env_vars = {
            "AMAZONQ_REFRESH_TOKEN": "test_rt",
            "AMAZONQ_CLIENT_ID": "test_cid",
            "AMAZONQ_CLIENT_SECRET": "test_cs",
            "PORT": "9090",
        }
        with patch.dict(os.environ, env_vars, clear=False), \
             patch.object(config_module, 'TOKEN_CACHE_FILE', cache_file):
            cfg = await config_module.read_global_config()
            assert cfg.refresh_token == "test_rt"
            assert cfg.client_id == "test_cid"
            assert cfg.client_secret == "test_cs"
            assert cfg.port == 9090

    @pytest.mark.asyncio
    async def test_read_config_missing_refresh_token(self, tmp_path):
        config_module._global_config = None
        config_module._config_lock = asyncio.Lock()
        cache_file = tmp_path / "no_cache.json"

        env_vars = {
            "AMAZONQ_REFRESH_TOKEN": "",
            "AMAZONQ_CLIENT_ID": "test_cid",
            "AMAZONQ_CLIENT_SECRET": "test_cs",
        }
        with patch.dict(os.environ, env_vars, clear=False), \
             patch.object(config_module, 'TOKEN_CACHE_FILE', cache_file):
            with pytest.raises(ValueError, match="AMAZONQ_REFRESH_TOKEN"):
                await config_module.read_global_config()

    @pytest.mark.asyncio
    async def test_read_config_loads_cached_token(self, tmp_path):
        config_module._global_config = None
        config_module._config_lock = asyncio.Lock()
        cache_file = tmp_path / "token_cache.json"

        expires = datetime.now() + timedelta(hours=1)
        cache_data = {
            "access_token": "cached_at",
            "refresh_token": "cached_rt",
            "expires_at": expires.isoformat(),
        }
        cache_file.write_text(json.dumps(cache_data))

        env_vars = {
            "AMAZONQ_REFRESH_TOKEN": "env_rt",
            "AMAZONQ_CLIENT_ID": "test_cid",
            "AMAZONQ_CLIENT_SECRET": "test_cs",
        }
        with patch.dict(os.environ, env_vars, clear=False), \
             patch.object(config_module, 'TOKEN_CACHE_FILE', cache_file):
            cfg = await config_module.read_global_config()
            assert cfg.access_token == "cached_at"
            assert cfg.refresh_token == "cached_rt"


class TestUpdateGlobalConfig:
    """Tests for update_global_config async function."""

    def setup_method(self):
        config_module._global_config = None

    @pytest.mark.asyncio
    async def test_update_access_token(self, tmp_path):
        config_module._global_config = None
        config_module._config_lock = asyncio.Lock()
        cache_file = tmp_path / "token_cache.json"

        env_vars = {
            "AMAZONQ_REFRESH_TOKEN": "rt",
            "AMAZONQ_CLIENT_ID": "cid",
            "AMAZONQ_CLIENT_SECRET": "cs",
        }
        with patch.dict(os.environ, env_vars, clear=False), \
             patch.object(config_module, 'TOKEN_CACHE_FILE', cache_file):
            await config_module.read_global_config()
            await config_module.update_global_config(
                access_token="new_at",
                expires_in=3600
            )
            cfg = await config_module.read_global_config()
            assert cfg.access_token == "new_at"
            assert cfg.token_expires_at is not None

    @pytest.mark.asyncio
    async def test_update_refresh_token(self, tmp_path):
        config_module._global_config = None
        config_module._config_lock = asyncio.Lock()
        cache_file = tmp_path / "token_cache.json"

        env_vars = {
            "AMAZONQ_REFRESH_TOKEN": "rt",
            "AMAZONQ_CLIENT_ID": "cid",
            "AMAZONQ_CLIENT_SECRET": "cs",
        }
        with patch.dict(os.environ, env_vars, clear=False), \
             patch.object(config_module, 'TOKEN_CACHE_FILE', cache_file):
            await config_module.read_global_config()
            await config_module.update_global_config(refresh_token="new_rt")
            cfg = await config_module.read_global_config()
            assert cfg.refresh_token == "new_rt"
