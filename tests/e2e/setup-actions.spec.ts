import { expect, test, type Page } from '@playwright/test';
import { lab, ready, transport } from './atelier-helpers';

const DATASETS = ['Circle', 'XOR', 'Gaussian', 'Spiral', 'Moons', 'Checker', 'Rings', 'Heart', 'Three-Class', 'Plane', 'Multi-Gauss'];
const PARTS = ['dataset', 'network', 'training'];

const setup = (page: Page) => page.getByRole('region', { name: 'Experiment setup' });
const footer = (page: Page) => page.locator('.atelier-setup-footer');
const apply = (page: Page) => page.getByRole('button', { name: 'Apply changes', exact: true });

async function openSetup(page: Page, width: number, height: number): Promise<void> {
    await page.setViewportSize({ width, height });
    await page.goto('./');
    await ready(page);
    await lab(page, 'Setup');
}

async function expectFullyInView(page: Page): Promise<void> {
    await expect(apply(page)).toBeInViewport({ ratio: 1 });
    // In the viewport is not enough: the play bar must not cover it.
    expect(await apply(page).evaluate((button) => {
        const box = button.getBoundingClientRect();
        return [box.top + 2, box.bottom - 2].every((y) => button.contains(document.elementFromPoint(box.left + box.width / 2, y)));
    })).toBe(true);
}

for (const [width, height] of [[1440, 900], [1024, 900], [768, 1024]]) test(`Apply is fully in view after choosing any dataset, in every part of the form at ${width}px`, async ({ page }) => {
    await openSetup(page, width, height);
    for (const name of DATASETS) {
        const tile = setup(page).locator('.atelier-datasets').getByRole('button', { name, exact: true });
        await tile.click();
        await expect(tile).toHaveAttribute('aria-pressed', 'true');
        await expectFullyInView(page);
        for (const part of PARTS) {
            await page.locator(`#setup-${part}`).evaluate((element) => element.scrollIntoView({ block: 'start' }));
            await expectFullyInView(page);
        }
    }
});

test('the dataset grid, preview and main fields fit on one screen', async ({ page }) => {
    await openSetup(page, 1024, 900);
    const parts = [
        page.locator('.atelier-datasets'),
        page.locator('.atelier-selected-preview'),
        page.getByLabel('Samples', { exact: true }),
        page.getByLabel('Noise (%)', { exact: true }),
    ];
    const boxes = await Promise.all(parts.map(async (part) => (await part.boundingBox())!));
    const bar = (await footer(page).boundingBox())!;
    const playBar = (await transport(page).boundingBox())!;
    const span = Math.max(...boxes.map((b) => b.y + b.height)) - Math.min(...boxes.map((b) => b.y));
    expect(span).toBeLessThanOrEqual(900 - bar.height - playBar.height);
    const [, preview, samples] = boxes;
    expect(samples.x).toBeGreaterThanOrEqual(preview.x + preview.width);
    expect(samples.y).toBeLessThan(preview.y + preview.height);
    for (const button of await page.getByRole('group', { name: 'Sample count presets' }).getByRole('button').all()) {
        const box = (await button.boundingBox())!;
        expect(box.width).toBeGreaterThanOrEqual(44);
        expect(box.height).toBeGreaterThanOrEqual(44);
    }
    for (const name of DATASETS) {
        const tile = (await page.locator('.atelier-datasets').getByRole('button', { name, exact: true }).boundingBox())!;
        expect(tile.width).toBeGreaterThanOrEqual(44);
        expect(tile.height).toBeGreaterThanOrEqual(44);
    }
    const clipped = await page.locator('.atelier-datasets button').evaluateAll((buttons) =>
        buttons.filter((button) => button.scrollWidth > button.clientWidth).map((button) => button.textContent));
    expect(clipped).toEqual([]);
});

test('the fields keep the full width while the preview is unavailable', async ({ page }) => {
    await openSetup(page, 1024, 900);
    await page.getByLabel('Noise (%)', { exact: true }).fill('101');
    await expect(page.locator('.atelier-selected-preview')).toHaveCount(0);
    const [fields, heading] = await Promise.all([
        setup(page).locator('#setup-dataset .atelier-form-grid').boundingBox(),
        setup(page).getByRole('heading', { name: 'Circle', exact: true }).boundingBox(),
    ]);
    expect(fields!.width).toBeGreaterThanOrEqual(400);
    expect(fields!.x).toBeCloseTo(heading!.x, 0);
});

/** Returns how far the sticky footer overlaps the focused control, or null once focus leaves Setup. */
function focusedOverlap(page: Page) {
    return page.evaluate(async () => {
        // Measure what is painted: the editor corrects WebKit's scroll in the next frame.
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        const active = document.activeElement as HTMLElement;
        const root = document.querySelector('.atelier-setup')!;
        if (!root.contains(active)) return null;
        const bar = root.querySelector('.atelier-setup-footer')!;
        const box = active.getBoundingClientRect();
        const name = `${active.tagName} ${active.getAttribute('aria-label') ?? active.textContent?.trim().slice(0, 30) ?? ''}`;
        if (bar.contains(active)) return { name, overlap: Math.max(0, box.bottom - innerHeight) };
        const top = bar.getBoundingClientRect().top;
        return { name, overlap: Math.max(0, Math.min(box.bottom, innerHeight) - top, box.bottom - innerHeight) };
    });
}

async function tabThrough(page: Page, key: 'Tab' | 'Shift+Tab'): Promise<number> {
    const covered: string[] = [];
    let count = 0;
    for (; count < 150; count++) {
        const state = await focusedOverlap(page);
        if (!state) break;
        if (state.overlap > 0.5) covered.push(`${state.name}: ${state.overlap}px`);
        await page.keyboard.press(key);
    }
    expect(covered).toEqual([]);
    expect(count).toBeLessThan(150);
    return count;
}

for (const [width, height] of [[1440, 900], [768, 1024]]) {
    test(`keyboard focus is never covered by the footer at ${width}x${height}`, async ({ page }) => {
        await openSetup(page, width, height);
        await expect(footer(page)).toHaveCSS('position', 'sticky');
        // Open everything optional so each section has all of its controls.
        await page.getByText('Start from a preset', { exact: true }).click();
        await page.getByLabel('Optimizer').selectOption('adam');
        await page.getByLabel('Schedule').selectOption('cosine');
        await page.getByLabel('Penalty').selectOption('l2');
        await page.getByLabel('Clipping').selectOption('global-norm');
        await setup(page).getByText('Start from a preset', { exact: true }).focus();
        expect(await tabThrough(page, 'Tab')).toBeGreaterThan(40);
        await apply(page).focus();
        expect(await tabThrough(page, 'Shift+Tab')).toBeGreaterThan(40);
    });
}

test('a slow click on a control partly under the footer still lands', async ({ page }) => {
    await openSetup(page, 1024, 900);
    await page.getByText('Start from a preset', { exact: true }).click();
    const preset = page.getByRole('group', { name: 'Recipe presets' }).getByRole('button').last();
    // Size the window so the bar covers almost half of the button.
    const button = (await preset.boundingBox())!;
    const bar = (await footer(page).boundingBox())!;
    const height = Math.round(button.y + button.height * 0.56 + 900 - bar.y);
    expect(height).toBeGreaterThan(600);
    await page.setViewportSize({ width: 1024, height });
    await expect.poll(async () => {
        const [a, b] = [(await preset.boundingBox())!, (await footer(page).boundingBox())!];
        return a.y + a.height - b.y;
    }).toBeGreaterThan(5);
    const at = (await preset.boundingBox())!;
    await page.mouse.move(at.x + at.width / 2, at.y + at.height * 0.5);
    await page.mouse.down();
    await page.waitForTimeout(100);
    await page.mouse.up();
    await expect(apply(page)).toBeEnabled();
});

for (const [label, width, height, zoom] of [
    ['a phone', 390, 844, 1],
    ['a short screen', 1440, 600, 1],
    ['200% zoom', 1440, 900, 2],
    ['200% zoom on a large screen', 2048, 1152, 2],
] as const) {
    test(`the footer stays in normal flow on ${label}`, async ({ page }) => {
        await openSetup(page, width, height);
        await page.evaluate((value) => { document.documentElement.style.zoom = String(value); }, zoom);
        await expect(footer(page)).toHaveCSS('position', 'static');
    });
}

test('the sticky footer is an opaque, bordered bar, including in forced colors', async ({ page }) => {
    await openSetup(page, 1440, 900);
    for (const forcedColors of ['none', 'active'] as const) {
        await page.emulateMedia({ forcedColors });
        await expect(footer(page)).toHaveCSS('position', 'sticky');
        await expect(footer(page)).toHaveCSS('border-top-style', 'solid');
        await expect(footer(page)).toHaveCSS('border-top-width', '1px');
        const bar = (await footer(page).boundingBox())!;
        // Beside Play the Lab scrolls on its own, so the footer sits at its bottom edge.
        const panel = (await page.getByRole('complementary', { name: 'Lab' }).boundingBox())!;
        expect(Math.abs(bar.y + bar.height - panel.y - panel.height)).toBeLessThanOrEqual(1.5);
        expect(bar.y + bar.height).toBeLessThanOrEqual((await transport(page).boundingBox())!.y);
        const look = await footer(page).evaluate((element) => {
            const style = getComputedStyle(element);
            const box = element.getBoundingClientRect();
            // Nothing scrolled beneath the bar may paint over it.
            const stray = [0.1, 0.3, 0.5, 0.7, 0.9].filter((at) =>
                !element.contains(document.elementFromPoint(box.left + box.width * at, box.top + box.height / 2)));
            return { background: style.backgroundColor, border: style.borderTopColor, stray };
        });
        expect(look.background).toMatch(/^rgb\(/);
        expect(look.border).not.toBe(look.background);
        expect(look.stray).toEqual([]);
    }
});

test('the unapplied note appears and clears without moving the actions', async ({ page }) => {
    for (const [width, height] of [[1440, 900], [768, 1024], [390, 844], [320, 700]]) {
        await openSetup(page, width, height);
        const note = footer(page).getByRole('status');
        // Measured against the bar itself: a sticky bar moves in document space as the page scrolls.
        const geometry = () => footer(page).evaluate((element) => {
            const bar = element.getBoundingClientRect();
            return [[bar.left, 0, bar.width, bar.height], ...[...element.querySelectorAll('p,button')].map((node) => {
                const box = node.getBoundingClientRect();
                return [box.left, box.top - bar.top, box.width, box.height];
            })].map((box) => box.map(Math.round));
        });
        await expect(note).toHaveText('');
        const clean = await geometry();
        const samples = page.getByLabel('Samples', { exact: true });
        const original = await samples.inputValue();
        await samples.fill('100');
        await expect(note).toHaveText('Unapplied changes');
        expect(await geometry()).toEqual(clean);
        await samples.fill(original);
        await expect(note).toHaveText('');
        expect(await geometry()).toEqual(clean);
    }
});

for (const width of [320, 390, 768, 1024, 1440]) {
    test(`Setup does not overflow the page at ${width}px`, async ({ page }) => {
        await openSetup(page, width, 900);
        await page.getByRole('button', { name: 'XOR', exact: true }).click();
        expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(1);
    });
}
