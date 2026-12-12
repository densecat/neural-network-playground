import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { URL } from 'node:url';

const workflow = (name) => readFileSync(new URL(`../.github/workflows/${name}.yml`, import.meta.url), 'utf8');
const precision = workflow('precision-lab-verification');

test('the main push interval reaches the selector, and no-tests cannot pass the package suite', () => {
    assert.match(precision, /fetch-depth: 0/);
    assert.ok(precision.includes('BEFORE_SHA: ${{ github.event.before }}'));
    assert.ok(precision.includes('run-with-evidence.mjs changed-tests -- node scripts/changed-web-tests.mjs'));
    assert.doesNotMatch(precision, /origin\/main\.\.\.HEAD/);
    const web = JSON.parse(readFileSync(new URL('../apps/web/package.json', import.meta.url), 'utf8'));
    assert.doesNotMatch(web.scripts.test, /passWithNoTests/);
});

test('source checksums survive extraction away from the runner and include the Git tree', () => {
    for (const name of ['release-verification', 'precision-lab-verification']) {
        assert.match(workflow(name), /git rev-parse 'HEAD\^\{tree\}'.*source-tree\.txt/);
        assert.match(workflow(name), /cd "\$RUNNER_TEMP\/(?:release|precision)-source"\n\s+sha256sum source\.tar\.gz > source\.sha256/);
    }
});

test('the browser setup allowance stays scoped to Precision Lab; deployment rebuilds the successful main SHA', () => {
    assert.match(precision, /browsers:\s+runs-on: ubuntu-latest\s+timeout-minutes: 40/);
    assert.match(precision, /timeout-minutes: 25\s+run: pnpm exec playwright install --with-deps chromium webkit/);
    assert.match(precision, /performance:\s+runs-on: macos-15\s+timeout-minutes: 20/);
    for (const name of ['ci', 'deploy', 'release-verification', 'performance-reference', 'precision-lab-workspace', 'precision-lab-verification']) {
        const versions = [...workflow(name).matchAll(/node-version: (\S+)/g)].map((m) => m[1]);
        assert.deepEqual([...new Set(versions)], ['20.20.2'], name);
    }
    const pages = workflow('deploy');
    assert.match(pages, /github\.event\.workflow_run\.conclusion == 'success'/);
    assert.match(pages, /github\.event\.workflow_run\.head_sha == github\.sha/);
    assert.match(pages, /ref: .*github\.event\.workflow_run\.head_sha.*\n[\s\S]*run: pnpm build/);
});
