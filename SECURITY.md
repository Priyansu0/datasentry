# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 1.x | ✅ |
| < 1.0 | ❌ |

## Data handling

DataSentry processes data locally. It makes no network requests while inspecting data, with one exception: HTML reports load `plotly.js` from the Plotly CDN when they are opened. Use `--offline` to embed it in the report instead. No telemetry is collected.

The dashboard can read any file the user running it can read. It binds to `127.0.0.1` by default; binding to another interface prints a warning. Do not expose the dashboard to untrusted networks.

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Use GitHub's
[private vulnerability reporting](https://github.com/Priyansu0/datasentry/security/advisories/new)
instead. Include:

- a description of the issue and its impact,
- steps or a minimal file to reproduce it,
- the DataSentry and Python versions.

We aim to acknowledge reports within 3 working days and to release a fix for confirmed issues within 30 days. We will credit you in the release notes unless you prefer otherwise.
