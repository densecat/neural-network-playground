import { execFileSync, spawnSync } from 'node:child_process';
import { resolve } from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

// [] means a known-empty selection. null means history is unavailable and
// requires the entire web suite, not a successful "no tests" receipt.
export function selectWebTests({ cwd = process.cwd(), ref, before, sha }) {
    const git = (...args) => execFileSync('git', args, {
        cwd, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'],
    });
    const head = git('rev-parse', 'HEAD').trim();
    if (!sha || head !== sha) throw new Error('Checkout differs from the requested push SHA');
    try {
        const base = ref === 'refs/heads/main' ? before : git('merge-base', 'origin/main', head).trim();
        if (!/^[0-9a-f]{40}$/.test(base) || /^0+$/.test(base)) return { base: null, tests: null };
        const paths = git('diff', '--name-only', '--diff-filter=ACMRT', '-z', base, head, '--', 'apps/web/src');
        return {
            base,
            tests: paths.split('\0')
                .filter((path) => /\.(test|spec)\.tsx?$/.test(path))
                .filter((path) => path !== 'apps/web/src/worker/scientificTrust.performance.test.ts')
                .map((path) => path.slice('apps/web/'.length)),
        };
    } catch {
        return { base: null, tests: null };
    }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
    const { GITHUB_REF: ref, BEFORE_SHA: before, GITHUB_SHA: sha } = process.env;
    const { base, tests } = selectWebTests({ ref, before, sha });
    if (tests === null) process.stdout.write('::warning::No usable comparison base. Running the full web suite.\n');
    else process.stdout.write(`Web change selection ${base} → ${sha}: ${tests.length} runnable test files.\n`);
    if (tests?.length !== 0) {
        const result = spawnSync('pnpm', [
            '--filter', '@nn-playground/web', 'exec', 'vitest', 'run',
            ...(tests ?? []), '--pool=forks', '--reporter=dot',
        ], { stdio: 'inherit', env: { ...process.env, NODE_OPTIONS: '--experimental-require-module' } });
        if (result.error) throw result.error;
        process.exitCode = result.status ?? 1;
    }
}
