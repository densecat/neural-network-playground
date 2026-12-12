# Maintenance and qualification guide

This is maintenance infrastructure, not a second product roadmap. Source authority, milestone status and release acceptance live in `NN-FORGE-LIVING-EXECUTION-PLAN.md`. State/controller ownership lives in `docs/architecture/state-ownership.md`. The approved work and its review are `2026-09-10-plan.md` and `2026-09-10-review.md` in this directory.

## Environment contract

The root manifest supports Node `^20.19.0 || ^22.13.0 || >=24` and pnpm `9.x`. The checked-in workflows select Node `20.20.2` and the root `packageManager` selects pnpm `9.15.9`. The Precision Lab browser jobs allow 40 minutes total, including a 25-minute cap for OS dependencies and browser installation. This does not extend individual Playwright timeouts or change retry, fail-fast or performance policy.

Do not silently upgrade a runtime, regenerate a lockfile, or add dependencies during cleanup. Install with `pnpm install --frozen-lockfile`; the committed lockfile and package manifests must match recovered dependencies. An incomplete offline store is an environment error, not a successful install. Recovered dependency archives can omit binaries/assets: a successful local compile does not prove complete font delivery or browser fidelity. GitHub's fresh install and exact-source artifacts remain the acceptance environment.

## Development checks

Run from the repository root:

```sh
node --test scripts/*.test.mjs
pnpm lint
pnpm typecheck
pnpm test
pnpm build
pnpm test:bundle
git diff --check
```

For a focused web suite use `pnpm --filter @nn-playground/web exec vitest run <src/path.test.tsx> --pool=forks`. Test helpers belong under `apps/web/src/test`. Use `makeSavedRunRecord` for the shared saved-artifact fixture; it fixes IDs/timestamps and clones nested recipe state. Keep expected results independent of production serializers. Restore mocks, clocks and subscriptions; do not replace completion conditions with arbitrary sleeps.

On a `main` push, the Precision Lab focused selector compares the push's before SHA with the checked-out after SHA, not with the updated `origin/main`. Topic branches start at their merge base with `origin/main`. Only surviving web test paths run; the scientific-trust timing test has its own gate. A known-empty selection is logged. An unavailable base runs the full web suite with a warning. A wrong checkout or a non-empty selection matching no tests fails. The separate full package regression step remains mandatory.

The unchanged gzip caps are entry 152245 bytes, InspectionPanel 7373 bytes and total JavaScript including worker 234161 bytes. The comparator implements the accepted five-pair performance contract against `ae09b9863ae90f8fb2f62545834fcc138755ba9a`. Do not raise limits or substitute a historical absolute diagnostic for that accepted comparison.

## Command receipts

For an end-to-end local recovery check, start with a clean tracked source tree and the pinned browsers. Run from the repository root and use a fresh directory per qualification mode:

```sh
export NN_FORGE_EVIDENCE_DIR="$(mktemp -d)"
env -u VITE_E2E_FAULTS node scripts/run-with-evidence.mjs build -- pnpm build
node scripts/run-with-evidence.mjs recovery -- pnpm test:e2e:recovery
env -u VITE_E2E_FAULTS node scripts/run-with-evidence.mjs recovery-rebuild -- pnpm build
node scripts/run-with-evidence.mjs fault-disabled -- pnpm exec playwright test tests/e2e/worker-recovery.spec.ts --grep '@fault-disabled'
node scripts/summarize-qualification.mjs recovery
```

The wrapper accepts a safe receipt name and a command/argument array after `--`; it does not evaluate a shell string. It streams raw stdout/stderr to `<name>.log` and records source commit/tree, tracked-source status, command, Node version, timestamps, exit status and signal in `<name>.json`. `NN_FORGE_EVIDENCE_DIR` overrides the default `qualification-evidence` directory. An unfinished command remains `running`; a missing executable fails; cancellation remains interrupted even when a child handles termination and exits zero. An uncatchable process kill may leave incomplete evidence, never a fabricated pass.

The summarizer supports `focused`, `preview`, `subpath`, `recovery`, and `performance`. Run it only after that mode's required commands; missing steps/reports result in non-passing evidence. It independently checks current tracked-source cleanliness, validates enumerated Playwright counts/result statuses, and retains skipped/flaky/interrupted distinctions. It limits detailed failures to eight and excerpts to 600 characters, retaining total/omitted counts. Raw logs and reports remain available separately.

Unwrapped Playwright runs still write `playwright-results.json`. Wrapped runs write `<phase>.playwright.json` in the evidence directory. The receipt and report identify the invocation, source SHA/tree, command, normal or injected build bytes, target URL, phase, and CI run/attempt when available. The summary checks the raw report SHA-256, command time window and preceding receipt, never a shared report left in the working directory. It expects the stock local preview at port 4173 or the non-isolated subpath fixture at port 4174. Each dedicated recovery phase must show one actual pass per engine with no skips. Ordinary smoke still skips injected startup on a normal build.

The dedicated `pnpm test:e2e:recovery` command checks its own invocation even outside the wrapper. It **leaves a fault-enabled build**; always rebuild normally before other checks, including after a failure. The verification workflows keep the first phase's HTML and traces in `recovery-evidence/` before rebuilding. The distinct raw JSON reports stay with their receipts.

## GitHub connector recovery sequence

1. Re-read main and the active branch ref. Fetch the workflow run for its exact SHA; do not rely on an earlier chat checkpoint.
2. Read job/step conclusions before downloading logs. A job can fail its bundle or browser gate while correctness passes.
3. Fetch the small `precision-summary-<mode>-<sha>` artifact first. Its `summary.json` includes source identity, step exits, bounded browser failures and bundle/performance results. It is a summary, not authority to override a failing GitHub job.
4. For more context fetch `precision-command-evidence-<mode>-<sha>`, the existing `precision-browser-<mode>-<sha>`, or `precision-performance-<sha>`. Full screenshots/traces stay in the browser artifact. Build provenance is retained when the build succeeds even if the later bundle guard fails.
5. Recover `precision-source-<sha>`, verify its archive hash and Git tree, and compare changed blobs before writing. Build a coherent Git tree/commit through the connector. Re-read the ref before a non-forced update; reconcile concurrent movement instead of overwriting it.
6. Inspect exact-head CI after publication. A reporting error, missing artifact or unreadable connector response is not proof of an application defect or a pass. Never merge/deploy based on missing evidence.

## Boundaries

Maintenance tests alone do not qualify a release. The September 12 completion resolves legacy-shell retirement and the saved-run overwrite; final exact-commit acceptance and deployment receipts live in completion PR #36 and the living execution plan. This maintenance workflow itself does not modify repository visibility or Pages settings.
