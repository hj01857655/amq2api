"""
AWS SDK headers construction utilities.

Consolidates the repeated pattern of building AWS-style request headers
used by both the token refresh flow and the Amazon Q API calls.
"""
import uuid


# Common AWS SDK metadata shared across all requests
_AWS_SDK_VERSION = "aws-sdk-rust/1.3.9"
_OS_TAG = "os/macos"
_LANG_TAG = "lang/rust/1.87.0"


def build_token_refresh_headers() -> dict:
    """Build headers for SSO OIDC token refresh requests."""
    return {
        "Content-Type": "application/json",
        "User-Agent": f"{_AWS_SDK_VERSION} {_OS_TAG} {_LANG_TAG}",
        "X-Amz-User-Agent": (
            f"{_AWS_SDK_VERSION} ua/2.1 api/ssooidc/1.88.0 "
            f"{_OS_TAG} {_LANG_TAG} m/E app/AmazonQ-For-CLI"
        ),
        "Amz-Sdk-Request": "attempt=1; max=3",
        "Amz-Sdk-Invocation-Id": str(uuid.uuid4()),
        "Accept": "*/*",
        "Accept-Encoding": "gzip, deflate, br",
    }


def build_amazonq_api_headers(access_token: str) -> dict:
    """Build headers for Amazon Q GenerateAssistantResponse requests."""
    return {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/x-amz-json-1.0",
        "X-Amz-Target": "AmazonCodeWhispererStreamingService.GenerateAssistantResponse",
        "User-Agent": (
            f"{_AWS_SDK_VERSION} ua/2.1 api/codewhispererstreaming/0.1.11582 "
            f"{_OS_TAG} {_LANG_TAG} md/appVersion-1.19.3 app/AmazonQ-For-CLI"
        ),
        "X-Amz-User-Agent": (
            f"{_AWS_SDK_VERSION} ua/2.1 api/codewhispererstreaming/0.1.11582 "
            f"{_OS_TAG} {_LANG_TAG} m/F app/AmazonQ-For-CLI"
        ),
        "X-Amzn-Codewhisperer-Optout": "true",
        "Amz-Sdk-Request": "attempt=1; max=3",
        "Amz-Sdk-Invocation-Id": str(uuid.uuid4()),
        "Accept": "*/*",
        "Accept-Encoding": "gzip, deflate, br",
    }
