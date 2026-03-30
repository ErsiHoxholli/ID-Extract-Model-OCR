# Datasets

This directory is for controlled development/training only.

## Production policy
- Do not persist uploaded KYC images in production.
- Process image bytes in memory.
- Log only non-PII operational metadata (latency, confidence, warning flags).

## Training policy
- Store data only with explicit legal approval.
- Encrypt at rest and restrict access.
- Use retention and deletion policies.
- Keep train/val/test split fixed: 70/15/15.

## Structure
- `samples/`: tiny sanitized images for local QA only.
