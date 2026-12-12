import { execFileSync, spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { createHash, randomUUID } from 'node:crypto';
import process from 'node:process';
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { summarizePlaywright, summarizeStep, readPlaywrightReport } from './summarize-qualification.mjs';

function report(statuses = ['expected']) {
    const stats = { expected: 0, unexpected: 0, flaky: 0, skipped: 0 };
    statuses.forEach((status) => { stats[status]++; });
    return { stats, errors: [], suites: [{ title: 'suite', specs: statuses.map((status, index) => ({
        title: `case ${index}`, tests: [{ projectName: 'chromium', status, results: [{
            status: status === 'expected' ? 'passed' : status === 'skipped' ? 'skipped' : 'failed',
            errors: status === 'unexpected' ? [{ message: '\u001b[31mwrong target\u001b[0m' }] : [],
        }] }],
    })) }] };
}

test('summarizes executed passing tests, retaining intentional skips separately', () => {
    const summary = summarizePlaywright(report(['expected', 'skipped']));
    assert.equal(summary.status, 'passed');
    assert.deepEqual(summary.counts, { expected: 1, unexpected: 0, flaky: 0, skipped: 1 });
});
test('does not call an all-skipped or empty suite passed', () => {
    assert.equal(summarizePlaywright(report(['skipped'])).status, 'skipped');
    assert.equal(summarizePlaywright(report([])).status, 'incomplete');
});
test('reports test and global failures with bounded, ANSI-free errors', () => {
    const input = report(['unexpected']);
    input.errors.push({ message: 'global failure' });
    const summary = summarizePlaywright(input);
    assert.equal(summary.status, 'failed');
    assert.equal(summary.failures[0].error, 'wrong target');
    assert.deepEqual(summary.errors, ['global failure']);
});
test('never converts a flaky result to a clean pass', () => {
    assert.equal(summarizePlaywright(report(['flaky'])).status, 'failed');
});
test('reports interrupted execution rather than claiming ordinary completion', () => {
    const input = report(['unexpected']);
    input.suites[0].specs[0].tests[0].results[0].status = 'interrupted';
    assert.equal(summarizePlaywright(input).status, 'interrupted');
});
test('rejects malformed and inconsistent result counts', () => {
    for (const input of [null, {}, { suites: [] }, { ...report(), stats: { expected: -1 } }]) {
        assert.equal(summarizePlaywright(input).status, 'invalid');
    }
    const input = report();
    input.stats.expected = 42;
    assert.equal(summarizePlaywright(input).status, 'invalid');
});
test('bounds failure evidence without losing total failure count', () => {
    const input = report(Array(30).fill('unexpected'));
    input.suites[0].specs.forEach((spec) => { spec.tests[0].results[0].errors[0].message = 'x'.repeat(20000); });
    const summary = summarizePlaywright(input);
    assert.equal(summary.counts.unexpected, 30);
    assert.equal(summary.failures.length, 8);
    assert.equal(summary.omittedFailures, 22);
    assert.ok(summary.failures[0].error.length <= 600);
    assert.ok(JSON.stringify(summary).length < 10000);
});
test('distinguishes missing report from invalid report', (t) => {
    const dir = mkdtempSync(join(tmpdir(), 'nn-summary-'));
    t.after(() => rmSync(dir, { recursive: true, force: true }));
    const path = join(dir, 'results.json');
    assert.equal(readPlaywrightReport(path).status, 'missing');
    writeFileSync(path, '{broken');
    assert.equal(readPlaywrightReport(path).status, 'invalid');
    writeFileSync(path, JSON.stringify(report()));
    assert.equal(readPlaywrightReport(path).status, 'passed');
    assert.ok(readFileSync(path).length > 0);
});

const receipt = () => ({ schemaVersion: 1, name: 'build', status: 'passed', exitCode: 0, signal: null,
    command: ['pnpm', 'build'], source: { sha: 'a'.repeat(40), tree: 'b'.repeat(40), trackedChanges: false },
    startedAt: '2026-09-10T00:00:00.000Z', completedAt: '2026-09-10T00:00:01.000Z' });
test('validates step receipts against the exact source rather than a green-looking label', () => {
    assert.equal(summarizeStep(receipt(), 'a'.repeat(40)).status, 'passed');
    assert.equal(summarizeStep(receipt(), 'c'.repeat(40)).status, 'invalid');
    assert.equal(summarizeStep({ ...receipt(), exitCode: 7 }, 'a'.repeat(40)).status, 'invalid');
    assert.equal(summarizeStep({ ...receipt(), source: { ...receipt().source, trackedChanges: true } }, 'a'.repeat(40)).status, 'invalid');
});
test('missing and incomplete step receipts cannot pass', () => {
    assert.equal(summarizeStep(null, 'a'.repeat(40)).status, 'missing');
    assert.equal(summarizeStep({ ...receipt(), status: 'running', completedAt: null, exitCode: null }, 'a'.repeat(40)).status, 'incomplete');
});
test('expected without executed results and contradictory results cannot pass', () => {
    const missing = report();
    missing.suites[0].specs[0].tests[0].results = [];
    assert.equal(summarizePlaywright(missing).status, 'invalid');
    const contradictory = report();
    contradictory.suites[0].specs[0].tests[0].results[0].status = 'failed';
    assert.equal(summarizePlaywright(contradictory).status, 'invalid');
});
test('expected failure tests remain expected, not reinterpreted as application defects', () => {
    const input = report();
    input.suites[0].specs[0].tests[0].expectedStatus = 'failed';
    input.suites[0].specs[0].tests[0].results[0].status = 'failed';
    assert.equal(summarizePlaywright(input).status, 'passed');
});
test('invalid source, signal, error and timestamp receipts cannot look successful', () => {
    for (const change of [
        { source: { ...receipt().source, tree: null } }, { signal: 'SIGTERM' },
        { error: 'spawn failed' }, { completedAt: '2026-09-09T00:00:00.000Z' },
        { exitCode: 256 }, { command: [null] },
    ]) assert.equal(summarizeStep({ ...receipt(), ...change }, 'a'.repeat(40)).status, 'invalid');
});

test('reads the installed Playwright JSON reporter, including an expected failure', (t) => {
    const require = createRequire(import.meta.url);
    const directory = mkdtempSync(join(tmpdir(), 'nn-real-reporter-'));
    t.after(() => rmSync(directory, { recursive: true, force: true }));
    const output = join(directory, 'results.json');
    const config = join(directory, 'playwright.config.cjs');
    writeFileSync(config, `module.exports = ${JSON.stringify({ testDir: directory, testMatch: 'probe.spec.cjs', outputDir: join(directory, 'output'), workers: 1, retries: 0, reporter: [['json', { outputFile: output }]] })};`);
    writeFileSync(join(directory, 'probe.spec.cjs'), `
        const { test, expect } = require(${JSON.stringify(require.resolve('@playwright/test'))});
        test('passing probe', () => expect(1).toBe(1));
        test('failing probe', () => expect(1).toBe(2));
        test.skip('intentional skip', () => {});
        test('expected failure', () => { test.fail(); expect(1).toBe(2); });
    `);
    const result = spawnSync(process.execPath, [require.resolve('@playwright/test/cli'), 'test', '--config', config], { encoding: 'utf8', timeout: 20000 });
    assert.equal(result.status, 1, result.stderr);
    const summary = readPlaywrightReport(output);
    assert.equal(summary.status, 'failed', JSON.stringify(summary));
    assert.deepEqual(summary.counts, { expected: 2, unexpected: 1, flaky: 0, skipped: 1 });
    assert.match(summary.failures[0].test, /failing probe/);
});

test('invalid expected and actual result status values cannot pass', () => {
    const input = report();
    input.suites[0].specs[0].tests[0].expectedStatus = 'invented';
    input.suites[0].specs[0].tests[0].results[0].status = 'invented';
    assert.equal(summarizePlaywright(input).status, 'invalid');
});

test('CLI refuses passing receipts when tracked source changes after the command', (t) => {
    const directory = mkdtempSync(join(tmpdir(), 'nn-summary-source-'));
    t.after(() => rmSync(directory, { recursive: true, force: true }));
    const git = (...args) => execFileSync('git', args, { cwd: directory, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
    git('init');
    writeFileSync(join(directory, 'source.txt'), 'before');
    git('add', 'source.txt');
    git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-m', 'fixture');
    const sha = git('rev-parse', 'HEAD');
    const tree = git('rev-parse', 'HEAD^{tree}');
    const evidence = join(directory, 'qualification-evidence');
    mkdirSync(evidence);
    const hash = (s) => createHash('sha256').update(s).digest('hex');
    const build = {
        ...receipt(), source: { sha, tree, trackedChanges: false }, id: randomUUID(), buildSha256: hash('output'),
        runId: process.env.GITHUB_RUN_ID ?? null, attempt: process.env.GITHUB_RUN_ATTEMPT ?? null,
    };
    const preview = {
        ...build, name: 'preview', command: ['pnpm', 'test:e2e'], id: randomUUID(), previousId: build.id,
        startedAt: '2026-09-10T00:00:02.000Z', completedAt: '2026-09-10T00:00:12.000Z',
        report: { path: 'preview.playwright.json' },
    };
    const raw = report(['expected', 'expected', 'skipped']);
    raw.suites[0].specs[1].tests[0].projectName = 'webkit';
    raw.stats.startTime = '2026-09-10T00:00:03.000Z';
    raw.stats.duration = 305;
    raw.config = { metadata: {
        targetMode: 'local', baseURL: 'http://127.0.0.1:4173/',
        phase: 'preview', receiptId: preview.id, sourceSha: sha, sourceTree: tree,
        buildSha256: build.buildSha256, commandSha256: hash(JSON.stringify(preview.command)),
        runId: build.runId, attempt: build.attempt,
    } };
    function save(input = raw, command = preview, source = build) {
        const bytes = JSON.stringify(input);
        writeFileSync(join(evidence, 'build.json'), JSON.stringify(source));
        writeFileSync(join(evidence, 'preview.json'), JSON.stringify({
            ...command, report: { ...command.report, sha256: hash(bytes) },
        }));
        writeFileSync(join(evidence, preview.report.path), bytes);
    }
    save();
    // A report left by another invocation in cwd is neither accepted nor required.
    writeFileSync(join(directory, 'playwright-results.json'), JSON.stringify(report()));
    const invoke = () => spawnSync(process.execPath, [resolve('scripts/summarize-qualification.mjs'), 'preview'], {
        cwd: directory, encoding: 'utf8', timeout: 10000,
        env: { ...process.env, NN_FORGE_EVIDENCE_DIR: evidence },
    });
    const clean = invoke();
    assert.equal(clean.status, 0, clean.stderr || clean.stdout);
    for (const patch of [
        { receiptId: randomUUID() }, { phase: 'subpath' }, { sourceSha: 'a'.repeat(40) },
        { targetMode: 'external' }, { baseURL: 'https://example.org/' }, { buildSha256: hash('older') },
        { commandSha256: hash('other command') }, { attempt: 'older-attempt' },
    ]) {
        save({ ...raw, config: { metadata: { ...raw.config.metadata, ...patch } } });
        assert.equal(invoke().status, 1, JSON.stringify(patch));
    }
    save({ ...raw, stats: { ...raw.stats, startTime: build.startedAt } });
    assert.equal(invoke().status, 1, 'old test');
    save(raw, { ...preview, command: ['pnpm', 'build'] });
    assert.equal(invoke().status, 1, 'wrong command');
    save(raw, preview, { ...build, id: randomUUID() });
    assert.equal(invoke().status, 1, 'replaced build');
    save(raw, preview, { ...build, completedAt: preview.completedAt });
    assert.equal(invoke().status, 1, 'build completed after test');
    save();
    writeFileSync(join(evidence, preview.report.path), JSON.stringify(raw, null, 2));
    assert.equal(invoke().status, 1, 'report bytes changed');
    rmSync(join(evidence, preview.report.path));
    assert.equal(invoke().status, 1, 'cwd report cannot fill missing phase report');
    save();
    writeFileSync(join(directory, 'source.txt'), 'after');
    const dirty = invoke();
    assert.equal(dirty.status, 1, dirty.stdout);
    assert.equal(JSON.parse(dirty.stdout).status, 'incomplete');
    assert.equal(JSON.parse(dirty.stdout).trackedChanges, true);
});


test('a syntactically valid receipt tree must match the qualified source tree', () => {
    assert.equal(summarizeStep(receipt(), 'a'.repeat(40), 'build', 'c'.repeat(40)).status, 'invalid');
    assert.equal(summarizeStep(receipt(), 'a'.repeat(40), 'build', 'b'.repeat(40)).status, 'passed');
});

test('dedicated recovery requires exactly one executed pass per engine in each phase', () => {
    for (const [phase, title] of [
        ['recovery', '@fault-enabled recovers from an injected startup failure'],
        ['fault-disabled', '@fault-disabled normal builds ignore the fault query'],
    ]) {
        function pair(statuses) {
            const input = report(statuses);
            input.suites[0].specs.forEach((spec, i) => {
                spec.title = title;
                spec.file = 'worker-recovery.spec.ts';
                spec.tests[0].projectName = i === 0 ? 'chromium' : 'webkit';
                spec.tests[0].expectedStatus = 'passed';
            });
            return input;
        }
        const both = () => pair(['expected', 'expected']);
        assert.equal(summarizePlaywright(both(), phase).status, 'passed');
        for (const statuses of [['expected'], ['expected', 'skipped'], ['skipped', 'expected'], ['expected', 'expected', 'expected']]) {
            assert.notEqual(summarizePlaywright(pair(statuses), phase).status, 'passed', String(statuses));
        }
        for (const change of [
            (spec) => { spec.tests[0].projectName = 'chromium'; },
            (spec) => { spec.title = 'an unrelated smoke check'; },
            (spec) => { spec.file = 'other.spec.ts'; },
            (spec) => { spec.tests[0].expectedStatus = 'failed'; spec.tests[0].results[0].status = 'failed'; },
            (spec) => { spec.tests[0].results.unshift({ status: 'failed' }); },
        ]) {
            const input = both();
            change(input.suites[0].specs[1]);
            assert.notEqual(summarizePlaywright(input, phase).status, 'passed');
        }
    }
});
