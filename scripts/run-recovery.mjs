import { spawnSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { constants } from 'node:os';
import { resolve } from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';
import { summarizePlaywright } from './summarize-qualification.mjs';

// A correct normal smoke bundle skips the injected test. That is not a
// successful dedicated recovery run, even though Playwright can exit zero.
export function runRecovery(args, env = process.env, launch = spawnSync) {
    const recoveryInvocation = randomUUID();
    const identity = { ...JSON.parse(env.NN_FORGE_REPORT_IDENTITY ?? '{}'), recoveryInvocation };
    const result = launch('playwright', ['test', ...args], {
        stdio: 'inherit', env: { ...env, NN_FORGE_REPORT_IDENTITY: JSON.stringify(identity) },
    });
    if (result.error) throw result.error;
    if (result.signal) return 128 + (constants.signals[result.signal] ?? 0);
    if (result.status !== 0) return result.status ?? 1;
    const report = JSON.parse(readFileSync(env.NN_FORGE_REPORT_FILE ?? 'playwright-results.json', 'utf8'));
    if (report.config?.metadata?.recoveryInvocation !== recoveryInvocation) {
        throw new Error('No fresh report from this recovery invocation');
    }
    if (summarizePlaywright(report, 'recovery').status !== 'passed') {
        throw new Error('Recovery requires an executed pass in Chromium and WebKit');
    }
    return 0;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
    try { process.exitCode = runRecovery(process.argv.slice(2)); }
    catch (error) { process.stderr.write(`Recovery verification failed: ${error.message}\n`); process.exitCode = 1; }
}
