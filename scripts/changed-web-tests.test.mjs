import { execFileSync } from 'node:child_process';
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdtempSync, mkdirSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { selectWebTests } from './changed-web-tests.mjs';

function fixture(t) {
    const cwd = mkdtempSync(join(tmpdir(), 'nn-web-tests-'));
    t.after(() => rmSync(cwd, { recursive: true, force: true }));
    const git = (...args) => execFileSync('git', args, { cwd, encoding: 'utf8' }).trim();
    const src = join(cwd, 'apps/web/src');
    mkdirSync(join(src, 'worker'), { recursive: true });
    git('init', '-q', '-b', 'main');
    function commit() {
        git('add', '-A');
        git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'fixture');
        return git('rev-parse', 'HEAD');
    }
    const put = (path, value = path) => writeFileSync(join(src, path), value);
    put('old.test.ts');
    put('kept.test.ts');
    const before = commit();
    git('update-ref', 'refs/remotes/origin/main', before);
    return { cwd, before, commit, git, put, src, ref: 'refs/heads/main' };
}

test('main push uses both commits even if origin/main already points at HEAD; skips dedicated performance and deleted files', (t) => {
    const f = fixture(t);
    f.put('kept.test.ts', 'new body');
    f.put('worker/scientificTrust.performance.test.ts');
    f.git('rm', '-q', 'apps/web/src/old.test.ts');
    f.commit();
    f.put('two words.spec.tsx');
    f.put('types.ts');
    const sha = f.commit();
    f.git('update-ref', 'refs/remotes/origin/main', sha);
    assert.deepEqual(selectWebTests({ ...f, sha }).tests, ['src/kept.test.ts', 'src/two words.spec.tsx']);
    assert.deepEqual(selectWebTests({ ...f, before: sha, sha }).tests, []);
});

test('topic uses merge base, keeps the rename destination, and ignores unrelated main edits', (t) => {
    const f = fixture(t);
    f.put('main.test.ts');
    f.git('update-ref', 'refs/remotes/origin/main', f.commit());
    f.git('checkout', '-qb', 'topic', f.before);
    renameSync(join(f.src, 'old.test.ts'), join(f.src, 'new.test.ts'));
    const sha = f.commit();
    const selected = selectWebTests({ ...f, ref: 'refs/heads/topic', before: sha, sha });
    assert.equal(selected.base, f.before);
    assert.deepEqual(selected.tests, ['src/new.test.ts']);
});

test('a deletion-only change is empty, unavailable history is not, and a wrong checkout fails', (t) => {
    const f = fixture(t);
    f.git('rm', '-q', 'apps/web/src/old.test.ts');
    const sha = f.commit();
    assert.deepEqual(selectWebTests({ ...f, sha }).tests, []);
    for (const before of [null, '0'.repeat(40), 'f'.repeat(40)]) {
        assert.equal(selectWebTests({ ...f, sha, before }).tests, null);
    }
    f.git('update-ref', '-d', 'refs/remotes/origin/main');
    assert.equal(selectWebTests({ ...f, sha, ref: 'refs/heads/topic' }).tests, null);
    assert.throws(() => selectWebTests({ ...f, sha: f.before }), /checkout/i);
});
