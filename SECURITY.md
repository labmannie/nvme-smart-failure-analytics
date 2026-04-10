# Security Policy

## Supported Versions

Security updates are currently provided for the latest code on the `main` branch.

| Version | Supported |
| --- | --- |
| Latest (main) | Yes |
| Older snapshots | No |

## Reporting a Vulnerability

If you discover a security issue, please report it privately before opening a public issue.

1. Email: `security@labmannie.dev`
2. Subject: `NVMe Health Core Security Report`
3. Include:
   - Affected component (`frontend-next`, `server.py`, or training pipeline)
   - Steps to reproduce
   - Impact assessment
   - Suggested remediation (optional)

### Response Targets

- Initial acknowledgement: within 72 hours
- Triage decision: within 7 business days
- Fix release target (critical/high): as soon as possible after confirmation

## Disclosure Policy

Please do not publicly disclose vulnerabilities until a fix or mitigation has been released.

## Security Hardening Notes

- Do not expose model training endpoints publicly.
- Deploy the Flask API behind HTTPS only.
- Restrict CORS to trusted frontend origins in production.
- Rotate secrets and API keys periodically.
- Keep Python and npm dependencies patched.
