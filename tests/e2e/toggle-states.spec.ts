import { expect, test, type Locator, type Page } from '@playwright/test';
import { learning, ready, transport, workspace } from './atelier-helpers';

async function look(button: Locator) {
    return button.evaluate((element) => {
        const style = getComputedStyle(element);
        const box = element.getBoundingClientRect();
        return {
            background: style.backgroundColor, color: style.color, border: style.borderTopColor,
            cue: style.boxShadow, width: box.width, height: box.height,
        };
    });
}

function contrast(a: string, b: string): number {
    const luminance = (rgb: string) => rgb.match(/[\d.]+/g)!.slice(0, 3).map(Number)
        .map((v) => v / 255).map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
        .reduce((total, v, i) => total + v * [0.2126, 0.7152, 0.0722][i], 0);
    const [light, dark] = [luminance(a), luminance(b)].sort((x, y) => y - x);
    return (light + 0.05) / (dark + 0.05);
}

async function expectSelection(page: Page, buttons: Locator, from: number, to: number) {
    const first = buttons.nth(from);
    const second = buttons.nth(to);
    await expect(first).toHaveAttribute('aria-pressed', 'true');
    await expect(second).toHaveAttribute('aria-pressed', 'false');
    await page.mouse.move(0, 0);
    const selected = await look(first);
    const unselected = await look(second);
    for (const key of ['background', 'color', 'border', 'cue'] as const) {
        expect(selected[key], `selected ${key}`).not.toBe(unselected[key]);
    }
    // Text is AA on its own fill; the inset bar is visible against it.
    expect(contrast(selected.color, selected.background)).toBeGreaterThanOrEqual(4.5);
    expect(contrast(selected.cue, selected.background)).toBeGreaterThanOrEqual(3);
    const canvas = await page.evaluate(() => getComputedStyle(document.body).backgroundColor);
    expect(contrast(unselected.color, canvas)).toBeGreaterThanOrEqual(4.5);

    await second.hover();
    const hovered = await look(second);
    expect(hovered.background, 'hover feedback').not.toBe(unselected.background);
    expect(hovered.cue, 'hover is not selected').toBe(unselected.cue);

    await second.click();
    await expect(second).toHaveAttribute('aria-pressed', 'true');
    await expect(first).toHaveAttribute('aria-pressed', 'false');
    await page.mouse.move(0, 0);
    const moved = await look(second);
    const released = await look(first);
    expect(moved).toMatchObject({ background: selected.background, color: selected.color, border: selected.border, cue: selected.cue });
    expect(released).toMatchObject({ background: unselected.background, color: unselected.color, border: unselected.border, cue: unselected.cue });
    // Selection must not resize either button.
    expect([moved.width, moved.height]).toEqual([unselected.width, unselected.height]);
    expect([released.width, released.height]).toEqual([selected.width, selected.height]);
}

for (const theme of ['light', 'dark'] as const) {
    test(`selected toggles are visible and follow clicks in ${theme}`, async ({ page }) => {
        await page.emulateMedia({ reducedMotion: 'reduce' });
        await page.setViewportSize({ width: 1440, height: 900 });
        await page.goto('./');
        await ready(page);
        await page.getByLabel('Color theme').selectOption(theme);

        await workspace(page, 'Network');
        await expectSelection(page, page.getByRole('group', { name: 'Topology view mode' }).getByRole('button'), 0, 1);
        await expectSelection(page, page.locator('.network-graph-legend__filters button'), 0, 1);

        await learning(page);
        await expectSelection(page, page.locator('.chart-tabs button'), 0, 1);

        await page.getByRole('tab', { name: 'Prediction', exact: true }).click();
        await expectSelection(page, page.locator('.decision-overlay-controls button'), 0, 1);

        await workspace(page, 'Setup');
        await page.getByRole('navigation', { name: 'Setup sections' }).getByRole('button', { name: 'Data', exact: true }).click();
        const presets = page.getByRole('group', { name: 'Sample count presets' }).getByRole('button');
        const current = (await presets.evaluateAll((all) => all.map((b) => b.getAttribute('aria-pressed')))).indexOf('true');
        await expectSelection(page, presets, current, current === 0 ? 1 : 0);
    });
}

test('selected toggles stay distinct with forced colors', async ({ page }) => {
    await page.emulateMedia({ forcedColors: 'active', reducedMotion: 'reduce' });
    await page.goto('./');
    await ready(page);
    await workspace(page, 'Network');
    const modes = page.getByRole('group', { name: 'Topology view mode' }).getByRole('button');
    await page.mouse.move(0, 0);
    const [selected, unselected] = [await look(modes.nth(0)), await look(modes.nth(1))];
    expect(selected.background).not.toBe(unselected.background);
    expect(contrast(selected.color, selected.background)).toBeGreaterThanOrEqual(4.5);
});

for (const [width, height] of [[1440, 21], [390, 36]] as const) {
    test(`transport status reserves its line at ${width}px`, async ({ page }) => {
        await page.setViewportSize({ width, height: 844 });
        await page.goto('./');
        await ready(page);
        const status = transport(page).getByRole('status');
        expect((await status.boundingBox())!.height).toBeCloseTo(height, 0);
        await page.getByRole('button', { name: 'Play training', exact: true }).click();
        await expect(transport(page)).toHaveAttribute('data-status', 'running');
        expect((await status.boundingBox())!.height).toBeCloseTo(height, 0);
        expect(await status.evaluate((e) => e.scrollHeight - e.clientHeight)).toBeLessThanOrEqual(1);
    });
}

test('current sections and the chosen lesson stay distinct with forced colors', async ({ page }) => {
    await page.emulateMedia({ forcedColors: 'active', reducedMotion: 'reduce' });
    await page.setViewportSize({ width: 1024, height: 768 });
    await page.goto('./');
    await ready(page);
    await workspace(page, 'Setup');
    const sections = page.getByRole('navigation', { name: 'Setup sections' }).getByRole('button');
    const underline = (button: Locator) => button.evaluate((e) => getComputedStyle(e).borderBottomWidth);
    expect(await underline(sections.nth(0))).toBe('3px');
    expect(await underline(sections.nth(1))).toBe('1px');

    await page.getByRole('button', { name: 'Lessons', exact: true }).click();
    const lessons = page.locator('.lesson-list button');
    await expect(lessons.nth(0)).toHaveAttribute('aria-pressed', 'true');
    const [chosen, other] = [await look(lessons.nth(0)), await look(lessons.nth(1))];
    expect(chosen.background).not.toBe(other.background);
    expect(contrast(chosen.color, chosen.background)).toBeGreaterThanOrEqual(4.5);
});
