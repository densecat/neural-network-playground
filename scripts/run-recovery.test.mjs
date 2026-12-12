import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { runRecovery } from './run-recovery.mjs';

test('dedicated recovery ignores stale reports and rejects exits without two executed passes', (t) => {
    const directory = mkdtempSync(join(tmpdir(), 'nn-recovery-'));
    t.after(() => rmSync(directory, { recursive: true, force: true }));
    const path = join(directory, 'recovery.playwright.json');
    const env = { NN_FORGE_REPORT_FILE: path, NN_FORGE_REPORT_IDENTITY: '{"receiptId":"bound"}' };
    function launch(command, args, options) {
        assert.equal(command, 'playwright');
        assert.deepEqual(args, ['test', '--grep', '@fault-enabled']);
        const metadata = JSON.parse(options.env.NN_FORGE_REPORT_IDENTITY);
        assert.equal(metadata.receiptId, 'bound');
        assert.ok(metadata.recoveryInvocation);
        const tests = ['chromium', 'webkit'].map((projectName) => ({
            projectName, status: 'expected', expectedStatus: 'passed', results: [{ status: 'passed', errors: [] }],
        }));
        writeFileSync(path, JSON.stringify({
            config: { metadata }, stats: { expected: 2, skipped: 0, unexpected: 0, flaky: 0 }, errors: [],
            suites: [{ specs: [{ title: '@fault-enabled injected worker failure', file: 'worker-recovery.spec.ts', tests }] }],
        }));
        return { status: 0 };
    }
    const run = (start) => runRecovery(['--grep', '@fault-enabled'], env, start);
    assert.equal(run(launch), 0);
    assert.throws(() => run(() => ({ status: 0 })), /invocation/);
    assert.equal(run(() => ({ status: 7 })), 7);
    assert.throws(() => run((...args) => {
        launch(...args);
        const old = JSON.parse(readFileSync(path, 'utf8'));
        old.suites[0].specs[0].tests[1].status = 'skipped';
        old.suites[0].specs[0].tests[1].results[0].status = 'skipped';
        old.stats.expected = 1;
        old.stats.skipped = 1;
        writeFileSync(path, JSON.stringify(old));
        return { status: 0 };
    }), /Chromium and WebKit/);
});
