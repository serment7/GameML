"""Unified LLM caller via local Claude CLI (subprocess) + Anthropic API for vision."""

import subprocess
import json
import logging
import os
import shutil
from typing import Optional

logger = logging.getLogger(__name__)


def _find_claude_cli() -> Optional[str]:
    """Find the claude CLI executable.

    On Windows, prefer the .cmd wrapper (required when passing custom env
    to subprocess.run, which can't resolve extensionless commands).
    """
    # Windows: .cmd first (subprocess needs explicit extension with custom env)
    candidates = [
        os.path.expanduser("~/AppData/Roaming/npm/claude.cmd"),
        os.path.expanduser("~/AppData/Roaming/npm/claude"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    path = shutil.which("claude")
    if path:
        return path
    return None


CLAUDE_CLI = _find_claude_cli()


def call_llm(
    prompt: str,
    system_prompt: str = "",
    max_tokens: int = 2000,
    output_format: str = "text",
) -> str:
    """Call LLM via the local claude CLI.

    Args:
        prompt: User prompt text.
        system_prompt: System prompt (prepended to the user prompt for CLI).
        max_tokens: Maximum response tokens.
        output_format: "text" or "json".

    Returns:
        Response text from the LLM.

    Raises:
        RuntimeError: If the CLI call fails.
    """
    if not CLAUDE_CLI:
        raise RuntimeError(
            "claude CLI not found. Install it with: npm install -g @anthropic-ai/claude-code"
        )

    # Build the full prompt (system + user combined for stdin)
    full_prompt = prompt
    if system_prompt:
        full_prompt = f"{system_prompt}\n\n---\n\n{prompt}"
    if output_format == "json":
        full_prompt += "\n\nIMPORTANT: Respond with ONLY valid JSON, no other text."

    # Call claude CLI with --print flag, pipe prompt via stdin to avoid
    # Windows command line length limit (~8191 chars)
    cmd = [
        CLAUDE_CLI,
        "--print",
    ]

    logger.debug(f"Calling claude CLI ({len(full_prompt)} chars)")

    # Remove CLAUDECODE (blocks nested sessions) and ANTHROPIC_API_KEY
    # (forces CLI to use subscription/OAuth auth instead of API credits)
    env = {k: v for k, v in os.environ.items()
           if k not in ("CLAUDECODE", "ANTHROPIC_API_KEY")}

    try:
        result = subprocess.run(
            cmd,
            input=full_prompt,
            capture_output=True,
            text=True,
            timeout=120,
            encoding="utf-8",
            env=env,
        )

        if result.returncode != 0:
            # CLI sometimes reports errors on stdout, not stderr
            error_msg = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(f"claude CLI error (exit {result.returncode}): {error_msg}")

        response = result.stdout.strip()

        if not response:
            raise RuntimeError("claude CLI returned empty response")

        logger.debug(f"claude CLI response: {len(response)} chars")
        return response

    except subprocess.TimeoutExpired:
        raise RuntimeError("claude CLI timed out after 120s")
    except FileNotFoundError:
        raise RuntimeError(f"claude CLI not found at: {CLAUDE_CLI}")


def call_llm_json(
    prompt: str,
    system_prompt: str = "",
    max_tokens: int = 2000,
) -> dict:
    """Call LLM and parse the response as JSON.

    Returns:
        Parsed JSON dict.
    """
    text = call_llm(prompt, system_prompt, max_tokens, output_format="json")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to extract JSON from text
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(text[start:end])

        # Try array
        start = text.find("[")
        end = text.rfind("]") + 1
        if start >= 0 and end > start:
            return json.loads(text[start:end])

        raise RuntimeError(f"Could not parse LLM response as JSON: {text[:200]}")


def _get_api_key() -> str:
    """Get the Anthropic API key from environment."""
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY not set. Required for vision (VLM) calls. "
            "Set it via: set ANTHROPIC_API_KEY=sk-ant-..."
        )
    return key


def call_vlm(
    image_b64: str,
    prompt: str,
    max_tokens: int = 500,
    model: str = "claude-sonnet-4-20250514",
) -> str:
    """Call VLM (vision) via Anthropic Messages API directly.

    The claude CLI does not support image input, so we use the HTTP API.

    Args:
        image_b64: Base64-encoded JPEG image.
        prompt: Text prompt to accompany the image.
        max_tokens: Maximum response tokens.
        model: Model ID to use.

    Returns:
        Response text from the VLM.
    """
    import urllib.request
    import urllib.error

    api_key = _get_api_key()

    body = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": image_b64,
                    },
                },
                {"type": "text", "text": prompt},
            ],
        }],
    }

    data = json.dumps(body).encode("utf-8")

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=data,
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )

    logger.debug(f"Calling Anthropic VLM API ({len(image_b64)} b64 chars)")

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Anthropic API error ({e.code}): {error_body[:500]}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Anthropic API connection error: {e.reason}")

    # Extract text from response
    content = result.get("content", [])
    texts = [c["text"] for c in content if c.get("type") == "text"]
    if not texts:
        raise RuntimeError(f"VLM returned no text content: {result}")

    response = " ".join(texts)
    logger.debug(f"VLM response: {len(response)} chars")
    return response
