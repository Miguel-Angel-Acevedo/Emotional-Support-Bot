import json
import os
import socket
import urllib.error
import urllib.request

from modules.settings import (
    LLM_MAX_TOKENS,
    LLM_PROVIDER,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL_NAME,
    OPENAI_API_KEY_ENV,
    OPENAI_BASE_URL,
    OPENAI_MODEL_NAME,
)


class LLMError(Exception):
    pass


def _post_json(url, payload, headers=None):
    request = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            **(headers or {}),
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=LLM_TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))

    except urllib.error.HTTPError as error:
        error_body = error.read().decode("utf-8", errors="replace")
        raise LLMError(f"HTTP {error.code}: {error_body}") from error

    except urllib.error.URLError as error:
        reason = getattr(error, "reason", None)

        if isinstance(reason, ConnectionRefusedError):
            raise LLMError(
                "Could not connect to Ollama. Open the Ollama app or run "
                "'ollama serve', then try again."
            ) from error

        if isinstance(reason, socket.timeout):
            raise LLMError("Ollama did not respond before the timeout.") from error

        raise LLMError(str(error)) from error


def _get_json(url):
    request = urllib.request.Request(url=url, method="GET")

    try:
        with urllib.request.urlopen(request, timeout=LLM_TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))

    except urllib.error.HTTPError as error:
        error_body = error.read().decode("utf-8", errors="replace")
        raise LLMError(f"HTTP {error.code}: {error_body}") from error

    except urllib.error.URLError as error:
        reason = getattr(error, "reason", None)

        if isinstance(reason, ConnectionRefusedError):
            raise LLMError(
                "Could not connect to Ollama. Open the Ollama app or run "
                "'ollama serve', then try again."
            ) from error

        if isinstance(reason, socket.timeout):
            raise LLMError("Ollama did not respond before the timeout.") from error

        raise LLMError(str(error)) from error


def _get_installed_ollama_models(base_url):
    data = _get_json(f"{base_url}/api/tags")
    models = data.get("models", [])

    return [
        item.get("name")
        for item in models
        if item.get("name")
    ]


def _resolve_ollama_model_name(base_url, requested_model):
    installed_models = _get_installed_ollama_models(base_url)

    if requested_model in installed_models:
        return requested_model

    if not installed_models:
        raise LLMError(
            "Ollama is running, but no models are installed. "
            f"Run 'ollama pull {requested_model}' in PowerShell."
        )

    fallback_model = installed_models[0]
    print(
        f"  Ollama model '{requested_model}' is not installed. "
        f"Using installed model '{fallback_model}' instead. "
        f"For faster responses, run 'ollama pull {requested_model}' in PowerShell.",
        flush=True
    )
    return fallback_model


def _generate_with_ollama(system_prompt, user_prompt, session_messages=None, progress_callback=None):
    base_url = os.getenv("EMOTION_BOT_OLLAMA_URL", OLLAMA_BASE_URL).rstrip("/")
    requested_model = os.getenv("EMOTION_BOT_OLLAMA_MODEL", OLLAMA_MODEL_NAME)
    model_name = _resolve_ollama_model_name(base_url, requested_model)

    print(f"  Using Ollama model: {model_name}", flush=True)

    messages = [
        {"role": "system", "content": system_prompt},
        *(session_messages or []),
        {"role": "user", "content": user_prompt},
    ]

    options = {
        "temperature": LLM_TEMPERATURE,
    }

    if LLM_MAX_TOKENS is not None:
        options["num_predict"] = LLM_MAX_TOKENS

    payload = {
        "model": model_name,
        "stream": True,
        "messages": messages,
        "options": options,
        "keep_alive": "5m",
    }

    request = urllib.request.Request(
        url=f"{base_url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    chunks = []

    try:
        with urllib.request.urlopen(request, timeout=LLM_TIMEOUT_SECONDS) as response:
            for line in response:
                if not line.strip():
                    continue

                data = json.loads(line.decode("utf-8"))
                chunk = data.get("message", {}).get("content", "")

                if chunk:
                    chunks.append(chunk)

                    if progress_callback is not None:
                        progress_callback(chunk)

                if data.get("done"):
                    break

    except TimeoutError as error:
        raise LLMError(
            "Ollama connected, but the local model took too long to respond. "
            "Try again now that the model is warmer, or install a smaller model "
            "such as 'llama3.2'."
        ) from error

    except urllib.error.HTTPError as error:
        error_body = error.read().decode("utf-8", errors="replace")

        if error.code == 404:
            raise LLMError(
                f"HTTP 404 from Ollama. Model '{model_name}' may not be installed. "
                f"Run 'ollama pull {model_name}' or change OLLAMA_MODEL_NAME in settings.py. "
                f"Ollama said: {error_body}"
            ) from error

        raise LLMError(f"HTTP {error.code}: {error_body}") from error

    except urllib.error.URLError as error:
        reason = getattr(error, "reason", None)

        if isinstance(reason, ConnectionRefusedError):
            raise LLMError(
                "Could not connect to Ollama. Open the Ollama app or run "
                "'ollama serve', then try again."
            ) from error

        if isinstance(reason, socket.timeout):
            raise LLMError("Ollama did not respond before the timeout.") from error

        raise LLMError(str(error)) from error

    content = "".join(chunks).strip()

    if not content:
        raise LLMError("Ollama returned an empty response.")

    return content


def _generate_with_openai_compatible(system_prompt, user_prompt, session_messages=None, progress_callback=None):
    api_key = os.getenv(OPENAI_API_KEY_ENV)

    if not api_key:
        raise LLMError(f"Missing {OPENAI_API_KEY_ENV} environment variable.")

    model_name = os.getenv("EMOTION_BOT_OPENAI_MODEL", OPENAI_MODEL_NAME)
    base_url = os.getenv("EMOTION_BOT_OPENAI_BASE_URL", OPENAI_BASE_URL).rstrip("/")

    messages = [
        {"role": "system", "content": system_prompt},
        *(session_messages or []),
        {"role": "user", "content": user_prompt},
    ]

    payload = {
        "model": model_name,
        "temperature": LLM_TEMPERATURE,
        "messages": messages,
    }

    if LLM_MAX_TOKENS is not None:
        payload["max_tokens"] = LLM_MAX_TOKENS

    headers = {"Authorization": f"Bearer {api_key}"}
    data = _post_json(f"{base_url}/chat/completions", payload, headers=headers)

    choices = data.get("choices", [])

    if not choices:
        raise LLMError("LLM provider returned no choices.")

    content = choices[0].get("message", {}).get("content", "").strip()

    if not content:
        raise LLMError("LLM provider returned an empty response.")

    return content


def generate_llm_response(system_prompt, user_prompt, session_messages=None, progress_callback=None):
    provider = os.getenv("EMOTION_BOT_LLM_PROVIDER", LLM_PROVIDER).lower().strip()

    if provider == "ollama":
        return _generate_with_ollama(
            system_prompt,
            user_prompt,
            session_messages=session_messages,
            progress_callback=progress_callback
        )

    if provider in {"openai", "openai-compatible"}:
        return _generate_with_openai_compatible(
            system_prompt,
            user_prompt,
            session_messages=session_messages,
            progress_callback=progress_callback
        )

    raise LLMError(f"Unknown LLM provider: {provider}")
