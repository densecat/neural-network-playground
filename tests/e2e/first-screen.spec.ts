import { expect, test, type Page } from '@playwright/test';
import { applyPreset, ready, transport, workspace } from './atelier-helpers';

const readout = (page: Page) => transport(page).locator('.atelier-readout');
const overflow = (page: Page) => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);

async function load(page: Page, width: number, height: number) {
    await page.setViewportSize({ width, height });
    await page.goto('./');
    await ready(page);
    await page.evaluate(async () => { await document.fonts.ready; });
}

for (const theme of ['light', 'dark'] as const) {
    test(`a first visit at 1440x900 shows training, the readout and all three plots in ${theme}`, async ({ page }) => {
        await load(page, 1440, 900);
        await page.getByLabel('Color theme').selectOption(theme);
        await expect(page.getByRole('complementary', { name: 'Getting started' })).toBeVisible();
        await expect(readout(page)).toContainText(/Test loss\d\.\d{4}/);
        const targets = [
            page.getByRole('button', { name: 'Play training', exact: true }),
            readout(page),
            page.locator('.atelier-data-plot'),
            page.locator('.network-graph-plot'),
            // The frame, not its canvas: WebKit rounds the canvas 2px wider than the frame that clips it.
            page.locator('.atelier-network-prediction .decision-boundary'),
            ...await page.locator('.network-graph-plot [data-neuron-key]').all(),
        ];
        expect(targets.length).toBeGreaterThan(15);
        for (const target of targets) await expect(target).toBeInViewport({ ratio: 0.999 });
        expect(await page.evaluate(() => window.scrollY)).toBe(0);

        // One slim row for the heading, and one line for the invitation.
        const row = async (selector: string) => (await page.locator(selector).boundingBox())!.height;
        expect(await row('.atelier-heading')).toBeLessThanOrEqual(48);
        expect(await row('.atelier-invitation')).toBeLessThanOrEqual(52);
    });
}

for (const [width, height] of [[1440, 900], [390, 844]] as const) {
    test(`training moves nothing at ${width}x${height}`, async ({ page }) => {
        await load(page, width, height);
        await page.getByRole('combobox', { name: 'Steps per frame' }).selectOption('50');
        const rects = () => page.locator([
            '.atelier-heading', '.atelier-transport', '.atelier-transport-position > div', '.atelier-readout dd',
            '[aria-label="Checkpoints"]', '.atelier-tabs', '.atelier-network', '.atelier-metrics',
            '.atelier-evaluation-note', '.atelier-evaluation-basis', '.atelier-footer',
        ].join(',')).evaluateAll((nodes) => nodes.map((node) => {
            const { x, y, width, height } = node.getBoundingClientRect();
            return { name: `${node.tagName}.${node.className}`, x, y: y + window.scrollY, width, height };
        }));
        const before = await rects();
        await page.evaluate(() => {
            const state = window as typeof window & { __shift?: number };
            state.__shift = 0;
            new PerformanceObserver((list) => {
                for (const entry of list.getEntries()) {
                    const shift = entry as PerformanceEntry & { value: number; hadRecentInput: boolean };
                    if (!shift.hadRecentInput) state.__shift! += shift.value;
                }
            }).observe({ type: 'layout-shift' });
        });
        await page.getByRole('button', { name: 'Play training', exact: true }).click();
        await expect.poll(async () => Number(await transport(page).getAttribute('data-model-step'))).toBeGreaterThanOrEqual(1500);
        const during = await rects();
        await page.getByRole('button', { name: 'Pause training', exact: true }).click();
        await expect(transport(page)).toHaveAttribute('data-status', 'paused');
        await expect(page.locator('.atelier-evaluation-basis')).toHaveText('Evaluation matches the current step.');
        await expect(readout(page)).not.toContainText('at step');
        const paused = await rects();
        for (const sample of [during, paused]) {
            expect(sample.length).toBe(before.length);
            sample.forEach((rect, index) => {
                for (const side of ['x', 'y', 'width', 'height'] as const) {
                    expect(Math.abs(rect[side] - before[index][side]), `${rect.name}.${side}`).toBeLessThanOrEqual(1);
                }
            });
        }
        expect(await page.evaluate(() => (window as typeof window & { __shift?: number }).__shift)).toBe(0);
    });
}

test('an evaluation behind a long-running model is labelled without growing the readout', async ({ page }) => {
    test.setTimeout(120_000);
    for (const width of [1440, 1360, 1280, 1200, 1024, 768, 760, 390, 375, 360, 320]) {
        await load(page, width, 900);
        const height = async () => (await readout(page).boundingBox())!.height;
        const before = await height();
        // The longest label the reserved width must hold.
        await readout(page).locator('.atelier-readout-step dd').evaluate((node) => { node.textContent = 'at step 1,000,000'; });
        expect(await height(), `${width}px`).toBe(before);
        expect(await readout(page).locator('dd').evaluateAll((nodes) => nodes.filter((node) => node.scrollWidth > node.clientWidth + 1).length), `${width}px`).toBe(0);
        expect(await overflow(page), `${width}px`).toBeLessThanOrEqual(0);
        const boxes = await transport(page).locator('button, select, .atelier-transport-position > div, .atelier-readout > div')
            .evaluateAll((nodes) => nodes.map((node) => node.getBoundingClientRect().toJSON() as DOMRect));
        boxes.forEach((a, i) => boxes.slice(i + 1).forEach((b) => expect(
            Math.min(a.right, b.right) - Math.max(a.left, b.left) > 0.5 && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 0.5,
            `${width}px: transport items overlap`,
        ).toBe(false)));
    }
});

for (const width of [320, 390, 768, 1024]) {
    test(`the first screen does not overflow at ${width}px and keeps 44px controls`, async ({ page }) => {
        await load(page, width, 844);
        expect(await overflow(page)).toBeLessThanOrEqual(0);
        // Title and actions share one row from a common phone width upwards.
        if (width >= 390) expect((await page.locator('.atelier-heading').boundingBox())!.height).toBeLessThanOrEqual(48);
        await page.getByRole('button', { name: 'Play training', exact: true }).click();
        await expect(readout(page)).toContainText('at step');
        expect(await overflow(page)).toBeLessThanOrEqual(0);
        const controls = page.locator('.atelier-heading button, .atelier-transport button, .atelier-transport select, .atelier-invitation button');
        for (const control of await controls.all()) {
            const box = (await control.boundingBox())!;
            expect(box.width).toBeGreaterThanOrEqual(44);
            expect(box.height).toBeGreaterThanOrEqual(44);
        }
        const buttons = await page.locator('.atelier-invitation button').evaluateAll((nodes) => nodes.map((node) => node.getBoundingClientRect().y));
        if (width >= 390) expect(new Set(buttons).size).toBe(1);
    });
}

for (const [kind, preset, accuracy] of [
    ['binary', null, true],
    ['three-class', 'Three-Class Softmax Lab', true],
    ['regression', 'Regression with No Hidden Layer', false],
] as const) {
    test(`the ${kind} readout reports the full evaluation`, async ({ page }) => {
        await load(page, 1440, 900);
        if (preset) {
            await applyPreset(page, preset);
            await workspace(page, 'Network');
        }
        await page.getByRole('button', { name: 'Run one training step' }).click();
        await expect(transport(page)).toHaveAttribute('data-model-step', '1');
        await expect(page.locator('.atelier-evaluation-step')).toHaveText('1.');
        const loss = await page.locator('.atelier-metrics > div').filter({ hasText: 'Test loss' }).locator('dd').evaluate((node) => node.firstChild!.textContent);
        await expect(readout(page)).toContainText(`Test loss${loss}`);
        await expect(readout(page).getByText('Test accuracy')).toHaveCount(accuracy ? 1 : 0);
        if (accuracy) await expect(readout(page)).toContainText(/Test accuracy\d+\.\d%/);
    });
}

test('a lesson started on a phone leads the workspace and keeps its state', async ({ page }) => {
    await load(page, 390, 844);
    await page.getByRole('button', { name: 'Lessons', exact: true }).click();
    await page.getByRole('combobox', { name: 'Guided lesson' }).selectOption({ label: 'Circle With One Hidden Layer' });
    await page.getByRole('button', { name: 'Start lesson and reset' }).click();
    const panel = page.getByRole('complementary', { name: 'Guided lesson mode' });
    const heading = panel.locator('.lesson-active h3');
    const above = async () => {
        await expect(heading).toBeInViewport();
        const [lesson, content, controls] = await Promise.all([
            panel.boundingBox(), page.locator('.atelier-workspace').boundingBox(), transport(page).boundingBox(),
        ]);
        expect(lesson!.y).toBeGreaterThanOrEqual(controls!.y + controls!.height);
        expect(lesson!.y + lesson!.height).toBeLessThanOrEqual(content!.y);
        expect(await page.locator('.atelier-workspace-layout').evaluate((layout) => layout.firstElementChild!.classList.contains('atelier-lesson-host'))).toBe(true);
        expect(await overflow(page)).toBeLessThanOrEqual(0);
    };
    await expect(panel.getByText(/^Step 1 of/)).toBeVisible();
    await above();

    await panel.getByRole('button', { name: 'Next lesson step' }).click();
    await expect(panel.getByText(/^Step 2 of/)).toBeVisible();
    const title = await heading.textContent();
    await panel.getByRole('button', { name: 'All lessons' }).click();
    await panel.getByRole('button', { name: /^Resume/ }).click();
    await expect(panel.getByText(/^Step 2 of/)).toBeVisible();
    await expect(heading).toHaveText(title!);
    await above();

    // Crossing the breakpoint reorders the panel without restarting it.
    await page.setViewportSize({ width: 1440, height: 900 });
    await expect.poll(async () => (await panel.boundingBox())!.x).toBeGreaterThan(700);
    await expect(panel.getByText(/^Step 2 of/)).toBeVisible();
    await page.setViewportSize({ width: 390, height: 844 });
    // A resize never hides the step someone is following.
    await expect(panel.getByText(/^Step 2 of/)).toBeVisible();
});

test('pausing leaves the prediction map at the reported step', async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('./');
    await ready(page);
    await page.getByLabel('Steps per frame').selectOption('50');
    for (let round = 0; round < 5; round++) {
        await page.getByRole('button', { name: 'Play training', exact: true }).click();
        await page.waitForTimeout(400);
        await page.getByRole('button', { name: 'Pause training', exact: true }).click();
        await expect.poll(async () => {
            const step = Number(await transport(page).getAttribute('data-model-step'));
            const grid = await page.getByText(/^Grid at step/).textContent();
            return Number(grid!.replace(/\D/g, '')) - step;
        }).toBe(0);
    }
});

test('starting a lesson from down the page shows its first step at 1440px', async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('./');
    await ready(page);
    await page.getByRole('button', { name: 'Lessons', exact: true }).click();
    await page.getByRole('button', { name: /Circle With One Hidden Layer/ }).click();
    const start = page.getByRole('button', { name: 'Start lesson and reset' });
    await start.scrollIntoViewIfNeeded();
    await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight));
    await start.click();
    await expect(page.getByRole('heading', { name: 'Read the circle shape' })).toBeInViewport({ ratio: 1 });
});
