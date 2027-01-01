import { expect, test, type Page } from '@playwright/test';
import { lab } from './atelier-helpers';

const MEMORY_KEY = 'nn-playground-experiment-memory-v2';
type GatedWindow = Window & { releaseDigest?: () => void; digestBlocked?: boolean; gateDigest?: boolean };

async function openHistory(page: Page) {
    await page.goto('./');
    await lab(page, 'Saved');
    const history = page.locator('.saved-runs');
    await expect(history.getByRole('button', { name: 'Save current run', exact: true })).toBeEnabled();
    return history;
}

test('two tabs preserve both saves when a stale save is delayed during validation', async ({ context, page }) => {
    const second = await context.newPage();
    // Delay storage notifications and one real digest to control the stale-tab
    // interleaving. Neither persistence nor worker results are replaced.
    await second.addInitScript(() => {
        window.addEventListener('storage', (event) => event.stopImmediatePropagation());
        const target = window as GatedWindow;
        const digest = crypto.subtle.digest.bind(crypto.subtle);
        crypto.subtle.digest = async (algorithm, data) => {
            if (target.gateDigest) {
                target.gateDigest = false;
                target.digestBlocked = true;
                await new Promise<void>((resolve) => { target.releaseDigest = resolve; });
            }
            return digest(algorithm, data);
        };
    });
    const firstHistory = await openHistory(page);
    const secondHistory = await openHistory(second);
    await second.evaluate(() => { (window as GatedWindow).gateDigest = true; });
    await secondHistory.getByRole('button', { name: 'Save current run', exact: true }).click();
    await expect.poll(() => second.evaluate(() => (window as GatedWindow).digestBlocked)).toBe(true);
    await firstHistory.getByRole('button', { name: 'Save current run', exact: true }).click();
    await expect(firstHistory.getByRole('article')).toHaveCount(1);
    const first = await page.evaluate((key) => JSON.parse(localStorage.getItem(key)!).records[0], MEMORY_KEY);
    await second.evaluate(() => (window as GatedWindow).releaseDigest?.());
    await expect(secondHistory.getByRole('button', { name: 'Save current run', exact: true })).toBeEnabled();
    await expect(secondHistory.getByRole('article')).toHaveCount(2);
    const stored = await page.evaluate((key) => JSON.parse(localStorage.getItem(key)!).records, MEMORY_KEY);
    expect(stored).toHaveLength(2);
    expect(stored.find((record: { id: string }) => record.id === first.id)).toEqual(first);
    expect(new Set(stored.map((record: { id: string }) => record.id)).size).toBe(2);
    await second.reload();
    await lab(second, 'Saved');
    await expect(secondHistory.getByRole('article')).toHaveCount(2);
});

test('a second tab waits while the first writer validates its envelope under the origin lock', async ({ context, page }) => {
    await page.addInitScript((key) => {
        const target = window as GatedWindow & { gateOnMemoryRead?: boolean };
        const getItem = Storage.prototype.getItem;
        Storage.prototype.getItem = function (name) {
            if (name === key && target.gateOnMemoryRead) {
                target.gateOnMemoryRead = false;
                target.gateDigest = true;
            }
            return getItem.call(this, name);
        };
        const digest = crypto.subtle.digest.bind(crypto.subtle);
        crypto.subtle.digest = async (algorithm, data) => {
            if (target.gateDigest) {
                target.gateDigest = false;
                target.digestBlocked = true;
                await new Promise<void>((resolve) => { target.releaseDigest = resolve; });
            }
            return digest(algorithm, data);
        };
    }, MEMORY_KEY);
    const firstHistory = await openHistory(page);
    await firstHistory.getByRole('button', { name: 'Save current run', exact: true }).click();
    await expect(firstHistory.getByRole('article')).toHaveCount(1);
    // A new run is validated before taking the lock. Force a real in-lock
    // revalidation: a same-tab storage edit leaves the first writer's cache stale.
    const seededRaw = await page.evaluate((key) => {
        const envelope = JSON.parse(localStorage.getItem(key)!);
        envelope.records[0].title = 'Externally edited seed';
        const raw = JSON.stringify(envelope);
        localStorage.setItem(key, raw);
        return raw;
    }, MEMORY_KEY);
    const second = await context.newPage();
    const secondHistory = await openHistory(second);
    await expect(secondHistory.getByRole('article', { name: 'Externally edited seed' })).toBeVisible();
    await page.evaluate(() => { (window as GatedWindow & { gateOnMemoryRead?: boolean }).gateOnMemoryRead = true; });
    await firstHistory.getByRole('button', { name: 'Save current run', exact: true }).click();
    await expect.poll(() => page.evaluate(() => (window as GatedWindow).digestBlocked)).toBe(true);
    await secondHistory.getByRole('button', { name: 'Save current run', exact: true }).click();
    await expect.poll(() => second.evaluate(async (key) => {
        const locks = await navigator.locks.query();
        return {
            held: locks.held?.filter((lock) => lock.name === key).length,
            pending: locks.pending?.filter((lock) => lock.name === key).length,
        };
    }, MEMORY_KEY)).toEqual({ held: 1, pending: 1 });
    expect(await second.evaluate((key) => localStorage.getItem(key), MEMORY_KEY)).toBe(seededRaw);
    await page.evaluate(() => (window as GatedWindow).releaseDigest?.());
    await expect(firstHistory.getByRole('article')).toHaveCount(3);
    await expect(secondHistory.getByRole('article')).toHaveCount(3);
    const records = await second.evaluate((key) => JSON.parse(localStorage.getItem(key)!).records, MEMORY_KEY);
    expect(records).toHaveLength(3);
    expect(new Set(records.map((record: { id: string }) => record.id)).size).toBe(3);
    expect(records).toContainEqual(JSON.parse(seededRaw).records[0]);
});

// WebKit keeps a per-process localStorage copy that can lag behind the Web Lock.
test('a second tab with a lagging localStorage view does not overwrite the first save', async ({ context, page }) => {
    type LaggingWindow = Window & { holdView?: () => void };
    const second = await context.newPage();
    await second.addInitScript((keys) => {
        window.addEventListener('storage', (event) => event.stopImmediatePropagation());
        const getItem = Storage.prototype.getItem;
        let held: Map<string, string | null> | null = null;
        let catchingUp = false;
        (window as LaggingWindow).holdView = () => {
            held = new Map(keys.map((key) => [key, getItem.call(localStorage, key)]));
        };
        Storage.prototype.getItem = function (name) {
            if (!held?.has(name)) return getItem.call(this, name);
            const old = held.get(name)!;
            if (!catchingUp) {
                catchingUp = true;
                setTimeout(() => { held = null; }, 100);
            }
            return old;
        };
    }, [MEMORY_KEY, `${MEMORY_KEY}-revision`]);
    const firstHistory = await openHistory(page);
    const secondHistory = await openHistory(second);
    await second.evaluate(() => (window as LaggingWindow).holdView?.());
    await firstHistory.getByRole('button', { name: 'Save current run', exact: true }).click();
    await expect(firstHistory.getByRole('article')).toHaveCount(1);
    const first = await page.evaluate((key) => JSON.parse(localStorage.getItem(key)!).records[0], MEMORY_KEY);
    await secondHistory.getByRole('button', { name: 'Save current run', exact: true }).click();
    await expect(secondHistory.getByRole('button', { name: 'Save current run', exact: true })).toBeEnabled();
    await expect(secondHistory.getByRole('article')).toHaveCount(2);
    const stored = await page.evaluate((key) => JSON.parse(localStorage.getItem(key)!).records, MEMORY_KEY);
    expect(stored).toHaveLength(2);
    expect(stored).toContainEqual(first);
});
