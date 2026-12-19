## Summary

<!-- Briefly explain what changed and why. -->

## Verification

List exact commands run and raw results (run heavy suites sequentially, never in parallel):

- [ ] `uv lock --check`
- [ ] `uv run --locked --no-sync pytest ...`
- [ ] `npm --prefix apps/web run build` (if frontend changed)
- [ ] `npm --prefix apps/web run test:e2e` (if UI/API workflow changed)

## Checklist

- [ ] Zero holdout or outer-fold leakage introduced (profiling, preprocessing, tuning, and MLP early stopping remain fold-local).
- [ ] One-time holdout evaluation gate and audit trail preserved.
- [ ] No untrusted pickle/joblib deserialization, paid cloud/AI dependencies, or user data/artifacts committed.
- [ ] Relevant documentation updated (`README.md`, `CHANGELOG.md`, `docs/`).
