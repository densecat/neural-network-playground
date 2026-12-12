import { createHash } from 'node:crypto';
import { lstatSync, readdirSync, readFileSync } from 'node:fs';
import { join, sep } from 'node:path';
import { isDeepStrictEqual } from 'node:util';

export const digest = (bytes) => createHash('sha256').update(bytes).digest('hex');

// Hash relative names as well as the bytes. Capture when the build finishes,
// when the reporter starts, and when the browser command exits.
export function buildDigest(root = 'apps/web/dist') {
    const manifest = [];
    for (const name of readdirSync(root, { recursive: true }).sort()) {
        const path = join(root, name);
        const stat = lstatSync(path);
        if (stat.isDirectory()) continue;
        if (!stat.isFile()) throw new Error(`Unexpected build entry: ${name}`);
        manifest.push([name.split(sep).join('/'), digest(readFileSync(path))]);
    }
    if (!manifest.some(([name]) => name === 'index.html')) throw new Error('Missing built index.html');
    return digest(JSON.stringify(manifest));
}

export const previousStep = {
    preview: 'build', subpath: 'build', recovery: 'build',
    'recovery-rebuild': 'recovery', 'fault-disabled': 'recovery-rebuild',
};

export const browserReport = (name) => `${name}.playwright.json`;

export function browserIdentity(receipt) {
    return {
        phase: receipt.name, receiptId: receipt.id, sourceSha: receipt.source.sha, sourceTree: receipt.source.tree,
        commandSha256: digest(JSON.stringify(receipt.command)), runId: receipt.runId, attempt: receipt.attempt,
    };
}

const fullSuite = [['pnpm', 'test:e2e'], ['pnpm', 'exec', 'playwright', 'test', '--max-failures=5']];
const commands = {
    build: [['pnpm', 'build']], 'recovery-rebuild': [['pnpm', 'build']],
    preview: fullSuite, subpath: fullSuite,
    recovery: [['pnpm', 'test:e2e:recovery']],
    'fault-disabled': [['pnpm', 'exec', 'playwright', 'test', 'tests/e2e/worker-recovery.spec.ts', '--grep', '@fault-disabled']],
};

export function validateBrowserStep(receipt, previous, { runId, attempt }) {
    if (!receipt.id || !/^[0-9a-f]{64}$/.test(receipt.buildSha256)
        || receipt.runId !== runId || receipt.attempt !== attempt
        || !commands[receipt.name].some((command) => isDeepStrictEqual(command, receipt.command))) {
        throw new Error('Browser job, build or command identity mismatch');
    }
    if (receipt.name === 'build') return;
    if (!previous?.id || receipt.previousId !== previous.id
        || Date.parse(previous.completedAt) > Date.parse(receipt.startedAt)) {
        throw new Error('Browser step does not follow its recorded predecessor');
    }
    // The recovery command builds its own injected bundle; the rebuild restores normal bytes.
    if (['preview', 'subpath', 'fault-disabled'].includes(receipt.name)
        && receipt.buildSha256 !== previous.buildSha256) throw new Error('Browser build changed after build command');
}

export function readBoundReport(directory, receipt) {
    const path = browserReport(receipt.name);
    if (receipt.report?.path !== path) throw new Error('Unexpected browser report path');
    const bytes = readFileSync(join(directory, path));
    if (digest(bytes) !== receipt.report.sha256) throw new Error('Browser report digest mismatch');
    const report = JSON.parse(bytes.toString('utf8'));
    const external = receipt.name === 'subpath';
    const expected = {
        ...browserIdentity(receipt), buildSha256: receipt.buildSha256,
        targetMode: external ? 'external' : 'local',
        baseURL: external ? 'http://127.0.0.1:4174/neural-network-playground/' : 'http://127.0.0.1:4173/',
    };
    if (Object.entries(expected).some(([key, value]) => value !== report.config?.metadata?.[key])) {
        throw new Error('Browser report does not identify this command, source, build and target');
    }
    const started = Date.parse(report.stats?.startTime);
    const duration = report.stats?.duration;
    if (!Number.isFinite(started) || !Number.isFinite(duration) || duration < 0
        || started < Date.parse(receipt.startedAt) || started + Math.floor(duration) > Date.parse(receipt.completedAt)) {
        throw new Error('Browser report time falls outside command execution');
    }
    return report;
}
