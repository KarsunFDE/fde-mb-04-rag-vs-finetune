# Nimbus Analytics — Product Facts

Nimbus Analytics is a product-analytics platform for SaaS teams. It ingests user-behavior
events, builds funnels and retention cohorts, and surfaces insights through dashboards and a
query API.

## Current release

> VOLATILE SOURCE. The latest release version advances every few weeks.

- The current generally-available release is **version 7.4**, shipped June 2026.
- Version 7.4 added native warehouse sync (Snowflake, BigQuery) and a redesigned funnel
  editor.
- The minimum supported SDK version is 5.0; SDKs below 5.0 are end-of-life.

## Capabilities (stable)

- Event ingestion via REST and client SDKs (JavaScript, iOS, Android, Python).
- Funnels, retention, paths, and cohort analysis.
- A SQL-compatible query API for custom analysis.
- Role-based access control with viewer, analyst, and admin roles.

## Limits (stable)

- A single event payload may not exceed 32 KB.
- Property names are limited to 255 characters.
- The query API allows up to 5 concurrent long-running queries per workspace.
