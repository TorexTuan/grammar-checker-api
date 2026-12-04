import json
import os
import re

import requests


GROQ_API_URL = 'https://api.groq.com/openai/v1/chat/completions'
GROQ_MODEL = os.getenv('GROQ_MODEL', 'openai/gpt-oss-120b')
GROQ_FALLBACK_MODEL = os.getenv('GROQ_FALLBACK_MODEL', 'openai/gpt-oss-20b')
GROQ_REQUEST_TIMEOUT_MS = int(os.getenv('GROQ_REQUEST_TIMEOUT_MS', '20000'))


class GroqResponse:
    def __init__(self, text):
        self.text = text


class _GroqModels:
    def __init__(self, client):
        self._client = client

    def generate_content(self, model, contents, config=None):
        config = config or {}
        messages = []
        if config.get('system_instruction'):
            messages.append({'role': 'system', 'content': config['system_instruction']})
        messages.append({'role': 'user', 'content': contents})
        payload = {
            'model': model,
            'messages': messages,
            'temperature': config.get('temperature', 0.1),
            'max_tokens': config.get('max_tokens', 8192),
        }
        # Parse JSON locally instead of forcing Groq's strict validator.
        # Some models emit escapes such as \\' inside feedback strings.
        response = requests.post(
            GROQ_API_URL,
            headers={'Authorization': f'Bearer {self._client.api_key}', 'Content-Type': 'application/json'},
            json=payload,
            timeout=self._client.timeout,
        )
        if not response.ok:
            try:
                detail = response.json()
            except ValueError:
                detail = response.text
            raise RuntimeError(f'{response.status_code} {detail}')
        data = response.json()
        try:
            text = data['choices'][0]['message']['content']
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError('Groq returned an invalid response.') from exc
        return GroqResponse(text or '')


class GroqClient:
    def __init__(self, api_key, timeout_ms=GROQ_REQUEST_TIMEOUT_MS):
        self.api_key = api_key
        self.timeout = max(1, timeout_ms) / 1000
        self.models = _GroqModels(self)


def get_groq_client(timeout_ms=GROQ_REQUEST_TIMEOUT_MS):
    api_key = os.getenv('GROQ_API_KEY', '').strip()
    return GroqClient(api_key, timeout_ms) if api_key else None


def parse_json_content(value):
    """Parse fenced/model JSON and repair the common invalid \\' escape."""
    text = str(value or '').strip()
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.IGNORECASE).strip()
    decoder = json.JSONDecoder()
    for candidate in (text, text.replace("\\'", "'")):
        for index, char in enumerate(candidate):
            if char not in '[{':
                continue
            try:
                parsed, _ = decoder.raw_decode(candidate[index:])
                return parsed
            except json.JSONDecodeError:
                continue
    raise ValueError('Groq returned invalid JSON.')
