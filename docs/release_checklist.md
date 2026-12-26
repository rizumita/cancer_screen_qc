# `cancer-screen-qc` `v0.1.0` Public Release Checklist

> **Important**: Automated tooling must **not** flip repository visibility, push tags, or submit external forum posts. All external publication steps below remain strictly for manual human execution and review.

## 1. License & Legal Compliance

- [x] `LICENSE` contains the **MIT License** text (`Copyright (c) 2026 Ryoichi Izumita`).
- [x] `pyproject.toml` declares `license = "MIT"`, `version = "0.1.0"`, and `requires-python = ">=3.11"`.
- [x] **Research Use Only** disclaimer is present in `README.md`, `docs/project_plan.md`, `src/cancer_screen_qc/report.py` (generated reports & drafts), and `docs/community_reports/*.md`.
- [ ] Confirm author attribution and third-party dependency licenses are acceptable for public OSS release.

## 2. Data-Redistribution Boundaries & Repository Hygiene

- [x] **No raw public datasets redistributed**: DepMap (`Model.csv`, `OmicsFusionFiltered.csv`), PRISM (Primary/Secondary), GDSC1/GDSC2 (`*.xlsx`), CTRPv2 (`CTRPv2.rds` / CTD² text files), and Cellosaurus files are **not** tracked in git.
- [x] `.gitignore` excludes `data/`, `results/`, `forum_drafts/`, `.venv/`, `dist/`, `build/`, and caches.
- [x] `README.md` credits official providers and instructs users to download raw files directly under each provider's license and terms of use.
- [ ] Check `git status` and staged diff before committing doc updates — confirm zero `data/`, `results/`, `forum_drafts/`, secrets, tokens, or PII (emails, phone numbers, credentials, local private paths).

## 3. CI, Tests, and Isolated Wheel Verification

- [x] `.github/workflows/ci.yml` runs `uv sync --extra dev`, `uv run pytest -v`, and an isolated `/tmp` wheel smoke test across Python `3.11` and `3.12`.
- [x] Local test suite passes cleanly: `.venv/bin/pytest -v` (**35/35 passed, 0 warnings**).
- [x] Isolated wheel smoke test passes outside the repository checkout (verifies `cancer-screen-qc audit --help` and bundled `cancer_screen_qc/data/canonical_fusions.yaml` via `get_default_catalog_path()`).
- [x] Temporary smoke-test directories (`/tmp/wheel_smoke_*`) and local build artifacts (`dist/`) cleaned up after verification.
- [ ] After pushing doc updates, confirm GitHub Actions CI passes green on `main`.

## 4. Documentation & Provenance Sync

- [x] `docs/project_plan.md` synced to `v0.1.0`:
  - Exact `2,993` definition (`slope <= 0` + finite `ic50` + `passed_str_profiling == True`; distinguishing `3,049` total, `2,981` `ic50 > 0` & STR-passed, `12` `ic50 == 0` & STR-passed, `56` STR-failed, `0` STR unavailable/unknown).
  - Zero stale `--ctrp-dir` references (actual `--ctrp` flag documented).
  - Sanger Cell Model Passports dedicated loader marked as **planned for `v0.2`**.
- [x] `docs/community_reports/depmap_lineage_fusion_report.md` cross-checked against `results/qc_summary.json` and `results/qc_lineage_fusion_alerts.csv`.
- [x] `docs/community_reports/prism_dose_response_qc_report.md` cross-checked against `results/qc_summary.json` and `results/forum_drafts/dose_response_inverted_curves_draft.md`.
- [x] `README.md` links `docs/project_plan.md`, `docs/release_checklist.md`, and both `docs/community_reports/*.md` drafts.

## 5. Community Disclosure Etiquette (Before Posting Externally)

- [ ] **Mandatory human review**: Read both drafts in `docs/community_reports/` line-by-line before copying to any forum.
- [ ] **Collaborative, non-accusatory tone**: Frame findings as reproducible QC observations for verification—not defects or confirmed contamination (especially for `ACH-002047` / `HIRS-BM`, rare non-lung `EML4::ALK` lines `C10`/`HS-PSS`/`SNU-324`, and GDSC extrapolated `IC50` fits).
- [ ] **Acknowledge existing annotations & conventions**: Mention `ACH-001275`'s existing `PublicComments` note, `drc` vs `dr4pl` Hill-slope sign conventions, and `165,195` reversed-asymptote fits in PRISM Secondary.
- [ ] **Tag maintainers appropriately**: Post to the official DepMap Forum / PRISM discussion categories and tag dataset maintainers politely only when asking for confirmation or documentation clarification.
- [ ] **Do not attach raw provider data**: Share only summary tables, SHA-256 hashes, dataset release names, and reproduction CLI commands.

## 6. Flipping Repository Visibility to Public (User Action Only)

Once you have reviewed all docs, committed/pushed as desired, and verified CI is green, run this command yourself:

```bash
gh repo edit rizumita/cancer_screen_qc --visibility public --accept-visibility-change-consequences
```

Post-publish checks:
- [ ] Verify `https://github.com/rizumita/cancer_screen_qc` renders `README.md`, `LICENSE`, and relative `docs/` links cleanly.
- [ ] Verify `git tag v0.1.0` / GitHub Release notes match the public repository state (or publish a `v0.1.1` / docs note if updated after the `v0.1.0` tag).
- [ ] Optionally post reviewed community reports to DepMap / PRISM forums and link any public discussion URLs from future release notes.
