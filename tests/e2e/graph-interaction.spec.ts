import { expect, test, type Page } from '@playwright/test';
import { identity, ready, transport } from './atelier-helpers';

const first = (page: Page) => page.getByRole('button', { name: 'Hidden 1, Neuron 1', exact: true });
const canvas = (page: Page) => page.getByRole('img', { name: 'Neural network graph', exact: true });
const clear = (page: Page) => page.getByRole('button', { name: 'Clear selection', exact: true });
const settle = (page: Page) => page.evaluate(() => new Promise<void>(done => requestAnimationFrame(() => requestAnimationFrame(() => done()))));

async function openGraph(page: Page, width: number, zoom = 1) {
    await page.setViewportSize({ width, height: 844 });
    await page.goto('./');
    await ready(page);
    await page.evaluate(async (value) => {
        await document.fonts.ready;
        if (value !== 1) document.documentElement.style.zoom = String(value);
    }, zoom);
    await settle(page);
    await page.getByRole('button', { name: 'Fit graph to view' }).click();
    await canvas(page).evaluate(el => el.scrollIntoView({ block: 'center' }));
    await settle(page);
    await expect(first(page)).not.toBeFocused();
    return identity(page);
}

for (const width of [320, 390]) {
    test.describe(`Graph targets at ${width}px`, () => {
        test.use({ hasTouch: true });
        for (const action of ['click', 'tap'] as const) test(`first ${action} selects without pre-focusing`, async ({ page }) => {
            const before = await openGraph(page, width);
            await first(page)[action]();
            await expect(first(page)).toHaveAttribute('aria-pressed', 'true');
            await clear(page).click();
            await expect(first(page)).toBeFocused();
            expect(await identity(page)).toEqual(before);
        });
        test('Fit shows all default neuron targets at usable sizes', async ({ page }) => {
            await openGraph(page, width);
            const clipped = await page.locator('.network-graph-plot').evaluate(plot => {
                const r = plot.getBoundingClientRect();
                return [...plot.querySelectorAll('button[data-neuron-key]')].filter(button => {
                    const b = button.getBoundingClientRect();
                    return b.x < r.x - 0.5 || b.right > r.right + 0.5 || b.y < r.y - 0.5 || b.bottom > r.bottom + 0.5 || b.width < 44 || b.height < 44;
                }).map(button => button.getAttribute('aria-label'));
            });
            expect(clipped).toEqual([]);
        });
    });
}

test('Reset invalidation does not redirect focus to a former selection', async ({ page }) => {
    const before = await openGraph(page, 390);
    await first(page).press('Enter');
    await expect(clear(page)).toBeVisible();
    const reset = page.getByRole('button', { name: 'Reset training' });
    // Reset itself is disabled during the worker request. Move focus within
    // the trusted click so the response must respect a newer user destination.
    const speed = page.getByRole('combobox', { name: 'Steps per frame' });
    await reset.evaluate(button => button.addEventListener('click', () => {
        document.querySelector<HTMLSelectElement>('select[aria-label="Steps per frame"]')!.focus();
    }, { once: true }));
    await reset.press('Enter');
    await expect(transport(page)).not.toHaveAttribute('data-model-generation', before.generation!);
    await ready(page);
    await expect(clear(page)).toHaveCount(0);
    await expect(speed).toBeFocused();
});

test('wrapping legend does not cover Clear selection at 200% document zoom', async ({ page }) => {
    const before = await openGraph(page, 320, 2);
    await first(page).press('Enter');
    await clear(page).evaluate(el => el.scrollIntoView({ block: 'center' }));
    expect(await clear(page).evaluate(el => {
        const r = el.getBoundingClientRect();
        return el.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2));
    })).toBe(true);
    await clear(page).click();
    await expect(first(page)).toBeFocused();
    expect(await identity(page)).toEqual(before);
});

for (const zoom of [1, 1.25, 2]) test(`graph pointer and wheel track displayed pixels at ${zoom * 100}% document zoom`, async ({ page }) => {
    const before = await openGraph(page, 390, zoom);
    // A bare point in the displayed plot, near where unscaled coordinates
    // would land on a node. Never bypass browser hit testing.
    const point = await canvas(page).evaluate((el, scale) => {
        const r = el.getBoundingClientRect();
        const boxes = [...document.querySelectorAll('[data-neuron-key]')].map(node => node.getBoundingClientRect());
        for (const b of boxes) {
            const x = Math.round(r.x + (b.x + b.width / 2 - r.x) / scale);
            const y = Math.round(r.y + (b.y + b.height / 2 - r.y) / scale);
            if (x < r.x + 4 || y < r.y + 4 || x + 24 >= r.right || y + 12 >= r.bottom) continue;
            if (boxes.every(box => x < box.x - 4 || x > box.right + 4 || y < box.y - 4 || y > box.bottom + 4)
                && document.elementFromPoint(x, y) === el) return { x, y };
        }
        throw new Error('No bare graph point found');
    }, zoom === 1 ? 2 : zoom);
    const position = () => first(page).evaluate(button => {
        const b = button.getBoundingClientRect();
        return { x: b.x + b.width / 2, y: b.y + b.height / 2, width: b.width };
    });
    await page.mouse.click(point.x, point.y);
    await settle(page);
    await expect(page.locator('[data-neuron-key][aria-pressed="true"]')).toHaveCount(0);
    const a = await position();
    await page.mouse.down();
    await page.mouse.move(point.x + 24, point.y + 12, { steps: 3 });
    await page.mouse.up();
    await settle(page);
    const b = await position();
    expect(b.x - a.x).toBeCloseTo(24, 0);
    expect(b.y - a.y).toBeCloseTo(12, 0);
    await page.mouse.wheel(0, -100);
    await expect.poll(async () => (await position()).width).toBeGreaterThan(b.width);
    const c = await position();
    const scale = c.width / b.width;
    expect(c.x - (point.x + 24)).toBeCloseTo((b.x - point.x - 24) * scale, 0);
    expect(c.y - (point.y + 12)).toBeCloseTo((b.y - point.y - 12) * scale, 0);
    // A horizontal wheel may scroll the document, but cannot pan or zoom
    // the graph. Compare in the plot's own frame, not relative to the window.
    const relativePosition = () => first(page).evaluate(button => {
        const b = button.getBoundingClientRect();
        const plot = button.closest('.network-graph-plot')!.getBoundingClientRect();
        return [b.left - plot.left, b.top - plot.top, b.width, b.height];
    });
    const relative = await relativePosition();
    await canvas(page).evaluate(el => el.addEventListener('wheel', () => { el.setAttribute('data-wheel-observed', 'yes'); }, { once: true }));
    await page.mouse.wheel(100, 0);
    await expect(canvas(page)).toHaveAttribute('data-wheel-observed', 'yes');
    await settle(page);
    expect(await relativePosition()).toEqual(relative);
    expect(await identity(page)).toEqual(before);
});
