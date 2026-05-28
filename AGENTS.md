# AGENTS.md — prompt2dataset-tsx Capability Contract

## Identity
This repo contains the prompt2dataset extraction pipeline configured for TSX ESG mandate.
All code is domain-portable. No mandate-specific hardcoding.

## Policy Enforcement
- All changes require PR + council approval
- Gate decisions are recorded in hermes.gate_decisions (Postgres)
- Extraction accuracy is measured against golden-final3 test set
- Schema changes must pass contract validation before merge
- MinIO evidence-vault is the canonical evidence store

## Agent Capabilities
- **Extraction:** layout_extract/ pipeline with vLLM :8430
- **Schema:** field_schema/contract.py validates all operations
- **Checkpoint:** layout_extract/checkpoint.py for crash recovery
- **Policy:** extract_policy/bandit.py for hop-radius optimization

## Safety Rails
- Never expose API keys or credentials
- Never run destructive operations without human approval
- All extraction output must include provenance (page, bbox, confidence)
- Wonder rounds capped at 3 iterations per field
