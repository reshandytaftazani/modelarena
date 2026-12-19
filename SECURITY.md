# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.x` | Yes |

## Security Architecture & Boundaries

ModelArena is designed as a **single-user, local-first desktop application** running on loopback (`127.0.0.1`):

- **Loopback-only API with per-session token:** `apps.api.server` binds to `127.0.0.1`, generates a fresh random session token on every startup, requires `X-ModelArena-Token` on protected endpoints (including `/health`), and keeps the token in browser memory only (never in `localStorage`, cookies, or URLs).
- **Private runtime storage:** Uploaded CSVs, SQLite databases, local MLflow artifacts, and generated reports are stored outside the repository and outside static web directories (default `%LOCALAPPDATA%/ModelArena` on Windows or `$XDG_DATA_HOME/modelarena` on Linux/macOS). Network shares and cloud-synchronized folders (OneDrive, Dropbox, Google Drive, iCloud) are rejected for active SQLite storage.
- **Bounded input validation:** Uploads enforce size (`<= 20 MB`), row count (`<= 50,000`), path-traversal rejection, and CSV content validation before processing.
- **No untrusted model deserialization:** ModelArena never loads user-supplied pickle, joblib, or arbitrary serialized model files.
- **Standalone offline HTML reports:** Exported ZIP reports contain static HTML/JSON/SVG only — zero `<script>` tags, zero external `http://`/`https://` assets, and zero serialized model weights.

### Out of Scope
- Multi-user authentication, remote network exposure, or defending against a hostile process already running as the same local OS user.

## Reporting a Vulnerability

If you discover a security issue (for example: path traversal, token leakage, XSS/HTML injection in offline reports, CORS bypass, or unsafe deserialization):

1. **Do not open a public GitHub issue** with exploit details.
2. Report privately via [GitHub Security Advisories](https://github.com/reshandytaftazani/modelarena/security/advisories/new) or contact the maintainer directly.
3. Include steps to reproduce, affected files/endpoints, and potential impact. We will acknowledge reports promptly and coordinate a fix before public disclosure.
