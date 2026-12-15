# Security Policy

## Default Deployment Posture

`ember-server` binds to `127.0.0.1:7777` by default, denies cross-origin requests unless explicitly allowlisted via `--cors-origin`, validates the `Host` header against DNS rebinding (`--allow-host` for reverse proxies), and denies `file://` image paths unless scoped under `--image-root`.

When exposing `ember-server` beyond loopback:
- Place it behind a TLS-terminating reverse proxy with rate limiting.
- Set `EMBER_API_KEY` (or `--api-key`, avoiding process-list exposure by preferring the environment variable).
- Explicitly allowlist only the intended proxy hostname via `--allow-host`.
- Note: enabling an API key protects all non-`OPTIONS` routes including `/` (the embedded dashboard does not inject API keys automatically; use API clients or a reverse proxy that attaches auth headers).

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately via GitHub Security Advisories on this repository rather than opening a public issue. Include reproduction steps, affected version (`ember-server --version`), and impact assessment.
