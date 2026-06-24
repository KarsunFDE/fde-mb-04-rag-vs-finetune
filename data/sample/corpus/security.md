# Nimbus Analytics — Security & Compliance

This page describes Nimbus Analytics' security posture. These facts are stable across
releases (good fine-tune candidates), but compliance certifications are renewed annually
(a mild volatility — a certification can lapse or be added).

## Data protection (stable)

- All data is encrypted in transit with TLS 1.2 or higher.
- All data is encrypted at rest using AES-256.
- Customer data is logically isolated per workspace; Nimbus uses a pool-tenancy model with a
  workspace_id partition key on every record.

## Access (stable)

- Administrators can enforce SSO via SAML 2.0 on Enterprise plans.
- Audit logs record every administrative action and are retained for 12 months.
- Personal data can be deleted on request to satisfy GDPR right-to-erasure.

## Certifications

> MILDLY VOLATILE. Certifications are renewed annually.

- Nimbus Analytics is currently **SOC 2 Type II** certified (audit completed March 2026).
- Nimbus is **GDPR** compliant and supports EU data residency in the eu-central-1 region.
- HIPAA compliance is **not** currently offered.
