"""
Unit tests for auth.py - token refresh logic.
"""
import asyncio
import os
import json
from unittest.mock import patch, AsyncMock, MagicMock
from datetime import datetime, timedelta

import pytest
import httpx

import config as config_module
from auth import TokenRefreshError, refresh_token_for_account, refresh_token


class TestTokenRefreshError:
    """Tests for TokenRefreshError exception."""

    def test_exception_creation(self):
        err = TokenRefreshError("something went wrong")
        assert str(err) == "something went wrong"
        assert isinstance(err, Exception)


class TestRefreshTokenForAccount:
    """Tests for refresh_token_for_account."""

    @pytest.mark.asyncio
    async def test_successful_refresh(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "accessToken": "new_access_token",
            "refreshToken": "new_refresh_token",
            "expiresIn": 3600
        }
        mock_response.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await refresh_token_for_account(
                refresh_token="rt_123",
                client_id="cid",
                client_secret="csec",
                token_endpoint="https://example.com/token"
            )

            assert result["access_token"] == "new_access_token"
            assert result["refresh_token"] == "new_refresh_token"
            assert result["expires_in"] == 3600

    @pytest.mark.asyncio
    async def test_refresh_uses_config_endpoint_when_not_provided(self):
        config_module._global_config = None
        config_module._config_lock = asyncio.Lock()

        env_vars = {
            "AMAZONQ_REFRESH_TOKEN": "rt",
            "AMAZONQ_CLIENT_ID": "cid",
            "AMAZONQ_CLIENT_SECRET": "cs",
            "AMAZONQ_TOKEN_ENDPOINT": "https://config-endpoint.com/token",
        }

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "accessToken": "at",
            "refreshToken": "rt2",
            "expiresIn": 7200
        }
        mock_response.raise_for_status = MagicMock()

        import tempfile
        from pathlib import Path
        tmp_cache = Path(tempfile.mktemp())

        with patch.dict(os.environ, env_vars, clear=False), \
             patch.object(config_module, 'TOKEN_CACHE_FILE', tmp_cache), \
             patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await refresh_token_for_account(
                refresh_token="rt_123",
                client_id="cid",
                client_secret="csec",
                # No token_endpoint provided, should use config
            )
            assert result["access_token"] == "at"

    @pytest.mark.asyncio
    async def test_refresh_http_error(self):
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized"
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "401", request=MagicMock(), response=mock_response
        )

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with pytest.raises(TokenRefreshError, match="HTTP"):
                await refresh_token_for_account(
                    refresh_token="bad_rt",
                    client_id="cid",
                    client_secret="csec",
                    token_endpoint="https://example.com/token"
                )

    @pytest.mark.asyncio
    async def test_refresh_network_error(self):
        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(
                side_effect=httpx.RequestError("Connection timeout", request=MagicMock())
            )
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with pytest.raises(TokenRefreshError, match="网络错误"):
                await refresh_token_for_account(
                    refresh_token="rt",
                    client_id="cid",
                    client_secret="csec",
                    token_endpoint="https://example.com/token"
                )

    @pytest.mark.asyncio
    async def test_refresh_missing_access_token_in_response(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "refreshToken": "new_rt",
            "expiresIn": 3600
            # Missing accessToken
        }
        mock_response.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with pytest.raises(TokenRefreshError, match="access_token"):
                await refresh_token_for_account(
                    refresh_token="rt",
                    client_id="cid",
                    client_secret="csec",
                    token_endpoint="https://example.com/token"
                )

    @pytest.mark.asyncio
    async def test_refresh_default_expires_in(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "accessToken": "at",
            "refreshToken": "rt",
            # No expiresIn
        }
        mock_response.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await refresh_token_for_account(
                refresh_token="rt",
                client_id="cid",
                client_secret="csec",
                token_endpoint="https://example.com/token"
            )
            # Default is 3600
            assert result["expires_in"] == 3600


class TestRefreshToken:
    """Tests for refresh_token (global config version)."""

    def setup_method(self):
        config_module._global_config = None

    @pytest.mark.asyncio
    async def test_refresh_token_success(self):
        config_module._global_config = None
        config_module._config_lock = asyncio.Lock()

        import tempfile
        from pathlib import Path
        tmp_cache = Path(tempfile.mktemp())

        env_vars = {
            "AMAZONQ_REFRESH_TOKEN": "global_rt",
            "AMAZONQ_CLIENT_ID": "global_cid",
            "AMAZONQ_CLIENT_SECRET": "global_cs",
        }

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "accessToken": "refreshed_at",
            "refreshToken": "refreshed_rt",
            "expiresIn": 7200
        }
        mock_response.raise_for_status = MagicMock()

        with patch.dict(os.environ, env_vars, clear=False), \
             patch.object(config_module, 'TOKEN_CACHE_FILE', tmp_cache), \
             patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await refresh_token()
            assert result is True

    @pytest.mark.asyncio
    async def test_refresh_token_failure(self):
        config_module._global_config = None
        config_module._config_lock = asyncio.Lock()

        import tempfile
        from pathlib import Path
        tmp_cache = Path(tempfile.mktemp())

        env_vars = {
            "AMAZONQ_REFRESH_TOKEN": "global_rt",
            "AMAZONQ_CLIENT_ID": "global_cid",
            "AMAZONQ_CLIENT_SECRET": "global_cs",
        }

        with patch.dict(os.environ, env_vars, clear=False), \
             patch.object(config_module, 'TOKEN_CACHE_FILE', tmp_cache), \
             patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_response = MagicMock()
            mock_response.status_code = 500
            mock_response.text = "Internal Server Error"
            mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
                "500", request=MagicMock(), response=mock_response
            )
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with pytest.raises(TokenRefreshError):
                await refresh_token()
