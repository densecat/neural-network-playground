import { readFileSync } from 'node:fs';
import { expect, test, type Page } from '@playwright/test';
import { applyPreset, lab, labTabs, learning, menu, ready, setTheme, transport } from './atelier-helpers';

const overflow = (page: Page) => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);

async function load(page: Page, width: number, height: number) {
    await page.setViewportSize({ width, height });
    await page.goto('./');
    await ready(page);
    await page.evaluate(async () => { await document.fonts.ready; });
}

/** What a visitor sees: controls and words that are actually visible. */
const clutter = (page: Page) => page.evaluate(() => {
    const visible = (element: Element) => element.checkVisibility() && !element.closest('.sr-only');
    let words = 0;
    const text = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (text.nextNode()) {
        const parent = text.currentNode.parentElement!;
        if (parent.closest('script, style, option, .skip-link, #network-graph-desc') || !visible(parent)) continue;
        words += text.currentNode.textContent!.trim().split(/\s+/).filter(Boolean).length;
    }
    return { words, controls: [...document.querySelectorAll('button, select, input, summary, a:not(.skip-link)')].filter((element) => element.checkVisibility()).length };
});

for (const [width, height] of [[1440, 900], [390, 844]] as const) for (const theme of ['light', 'dark'] as const) {
    test(`all of Play fits a ${width}x${height} screen in ${theme}, before and after learning`, async ({ page }) => {
        await load(page, width, height);
        await setTheme(page, theme);
        await expect(page.getByRole('heading', { level: 1, name: 'Can it fence in the blue dots?' })).toBeVisible();
        const targets = [
            page.getByRole('heading', { level: 1 }),
            page.locator('.atelier-learning-status'),
            page.locator('.play-bar'),
            page.locator('.network-graph-plot'),
            // The frame, not its canvas: WebKit rounds the canvas 2px wider than the frame that clips it.
            page.locator('.atelier-network-prediction .decision-boundary'),
            ...await page.locator('.network-graph-plot [data-neuron-key]').all(),
        ];
        if (width === 1440) targets.push(page.locator('.atelier-data-plot'));
        expect(targets.length).toBeGreaterThan(15);
        const check = async () => {
            for (const target of targets) await expect(target).toBeInViewport({ ratio: 0.999 });
            expect(await page.evaluate(() => document.documentElement.scrollHeight - innerHeight)).toBeLessThanOrEqual(0);
            const { words, controls } = await clutter(page);
            expect(words).toBeLessThanOrEqual(100);
            expect(controls).toBeLessThanOrEqual(24);
        };
        await check();
        await page.getByRole('button', { name: 'Play training', exact: true }).click();
        await expect.poll(async () => Number(await transport(page).getAttribute('data-model-step'))).toBeGreaterThan(200);
        await page.getByRole('button', { name: 'Pause training', exact: true }).click();
        await check();
    });
}

for (const [width, height] of [[1440, 900], [390, 844]] as const) {
    test(`training moves nothing at ${width}x${height}`, async ({ page }) => {
        await load(page, width, height);
        await page.getByRole('combobox', { name: 'Steps per frame' }).selectOption('50');
        const rects = () => page.locator([
            '.atelier-heading > *', '.atelier-network > section', '.network-graph-plot', '.decision-boundary',
            '.play-bar', '.play-bar button', '.play-bar select', '.play-score', '.play-score dd', '.play-curve', '.play-progress', '.play-progress p',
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

test('the play bar holds its longest values at every width', async ({ page }) => {
    await load(page, 1440, 900);
    // A change in training would write over these; nothing is running.
    await transport(page).evaluate((bar) => {
        bar.querySelector('.play-progress strong')!.textContent = '1,000,000';
        bar.querySelector('.play-progress [role=status]')!.textContent = 'Preparing the model and dataset…';
        bar.querySelector('.play-score dd')!.textContent = '1.2e+10';
    });
    for (const width of [1440, 1360, 1280, 1200, 1024, 768, 760, 390, 375, 360, 320]) {
        await page.setViewportSize({ width, height: 900 });
        // The bar picks its layout on the frame after a resize.
        const layout = width < 360 ? 'tiny' : width < 760 ? 'phone' : width < 900 ? 'tablet' : null;
        await expect.poll(() => page.locator('.atelier').getAttribute('data-bar')).toBe(layout);
        expect(await overflow(page), `${width}px`).toBeLessThanOrEqual(0);
        const parts = await transport(page).locator('button, select, .play-score, .play-curve, .play-progress')
            .evaluateAll((nodes) => nodes.map((node) => ({ box: node.getBoundingClientRect().toJSON() as DOMRect, name: node.className, cut: node.scrollWidth > node.clientWidth + 1 })));
        parts.forEach(({ box: a, name, cut }, i) => {
            expect(cut, `${width}px: ${name} is cut`).toBe(false);
            parts.slice(i + 1).forEach(({ box: b, name: other }) => expect(
                Math.min(a.right, b.right) - Math.max(a.left, b.left) > 0.5 && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 0.5,
                `${width}px: ${name} overlaps ${other}`,
            ).toBe(false));
        });
    }
});

for (const width of [320, 390, 768, 1024]) {
    test(`the first screen does not overflow at ${width}px and keeps 44px controls`, async ({ page }) => {
        await load(page, width, 844);
        expect(await overflow(page)).toBeLessThanOrEqual(0);
        await page.getByRole('button', { name: 'Play training', exact: true }).click();
        await expect(transport(page)).toHaveAttribute('data-status', 'running');
        expect(await overflow(page)).toBeLessThanOrEqual(0);
        for (const control of await page.locator('.atelier-header button, .play-bar button, .play-bar select').all()) {
            const box = (await control.boundingBox())!;
            expect(box.width).toBeGreaterThanOrEqual(44);
            expect(box.height).toBeGreaterThanOrEqual(44);
        }
    });
}

for (const [kind, preset] of [
    ['binary', null],
    ['three-class', 'Three-Class Softmax Lab'],
    ['regression', 'Regression with No Hidden Layer'],
] as const) {
    test(`the ${kind} score is the full evaluation on unseen dots`, async ({ page }) => {
        await load(page, 1440, 900);
        if (preset) await applyPreset(page, preset);
        await learning(page);
        await page.getByRole('button', { name: 'Run one training step' }).click();
        await expect(transport(page)).toHaveAttribute('data-model-step', '1');
        await expect(page.locator('.atelier-evaluation-step')).toHaveText('1.');
        const exact = (name: string) => page.locator('.atelier-metrics > div').filter({ hasText: name }).locator('dd').evaluate((node) => Number.parseFloat(node.firstChild!.textContent!));
        const score = page.locator('.play-score');
        const shown = Number.parseFloat(await score.locator('dd').innerText());
        if (kind === 'regression') {
            await expect(score).toContainText('wrong on dots it never saw');
            await expect(score.locator('dt')).toHaveAttribute('title', 'Test loss');
            expect(Math.abs(shown - await exact('Test loss'))).toBeLessThanOrEqual(0.001);
        } else {
            await expect(score).toContainText('right on dots it never saw');
            await expect(score.locator('dt')).toHaveAttribute('title', 'Test accuracy');
            expect(shown).toBe(Math.floor(await exact('Test accuracy')));
        }
        await expect(page.locator('.play-progress')).toContainText('1 tries');
    });
}

test('a returning visitor whose last screen no longer exists lands on its new place', async ({ page }) => {
    const states = [
        [{ workspaceTab: 'results', resultsTab: 'errors' }, 'Numbers'],
        [{ workspaceTab: 'setup', setupTab: 'training' }, 'Setup'],
        [{ workspaceTab: 'inspect', inspectTab: 'gradients' }, 'Under the hood'],
        [{ destination: 'saved-runs' }, 'Saved'],
        [{ workspaceTab: 'network' }, null],
    ] as const;
    await load(page, 1440, 900);
    for (const [state, section] of states) {
        await page.evaluate((stored) => localStorage.setItem('nn-playground-layout-v2', JSON.stringify({ state: stored, version: 0 })), state);
        await page.reload();
        await ready(page);
        const button = page.getByRole('button', { name: 'Lab', exact: true });
        await expect(button).toHaveAttribute('aria-expanded', String(section !== null));
        if (section) await expect(labTabs(page).getByRole('tab', { name: section, exact: true })).toHaveAttribute('aria-selected', 'true');
    }
});

test('a lesson started on a phone leads the workspace and keeps its state', async ({ page }) => {
    await load(page, 390, 844);
    await menu(page, 'Lessons');
    await page.getByRole('combobox', { name: 'Guided lesson' }).selectOption({ label: 'Circle With One Hidden Layer' });
    await page.getByRole('button', { name: 'Start lesson and reset' }).click();
    const panel = page.getByRole('complementary', { name: 'Guided lesson mode' });
    const heading = panel.locator('.lesson-active h3');
    const above = async () => {
        await expect(heading).toBeInViewport();
        const [lesson, content, header] = await Promise.all([
            panel.boundingBox(), page.locator('.atelier-workspace').boundingBox(), page.getByRole('banner').boundingBox(),
        ]);
        expect(lesson!.y).toBeGreaterThanOrEqual(header!.y + header!.height);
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
    await lab(page, 'Numbers');
    await page.getByLabel('Steps per frame').selectOption('50');
    for (let round = 0; round < 5; round++) {
        await page.getByRole('button', { name: 'Play training', exact: true }).click();
        await page.waitForTimeout(400);
        await page.getByRole('button', { name: 'Pause training', exact: true }).click();
        await expect.poll(async () => {
            const step = Number(await transport(page).getAttribute('data-model-step'));
            const grid = await page.getByText(/^Prediction grid at model step/).textContent();
            return Number(grid!.match(/step ([\d,]+)/)![1].replaceAll(',', '')) - step;
        }).toBe(0);
    }
});

test('starting a lesson from down the page shows its first step at 1440px', async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('./');
    await ready(page);
    await menu(page, 'Lessons');
    await page.getByRole('button', { name: /Circle With One Hidden Layer/ }).click();
    const start = page.getByRole('button', { name: 'Start lesson and reset' });
    await start.scrollIntoViewIfNeeded();
    await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight));
    await start.click();
    await expect(page.getByRole('heading', { name: 'Read the circle shape' })).toBeInViewport({ ratio: 1 });
});

test('a link shared from 2.0 opens its own settings, not the new starting experiment', async ({ page }) => {
    // What 2.0 wrote for its default experiment: circle, 4 and 4 neurons, plain gradient descent at 0.03.
    await page.goto('./#v=2&r=eyJraW5kIjoibm4tcGxheWdyb3VuZC1leHBlcmltZW50IiwicmVjaXBlIjp7ImRhdGEiOnsibm9pc2UiOjAsInNhbXBsZUNvdW50IjozMDAsInNlZWQiOjQyLCJ0cmFpbkZyYWN0aW9uIjowLjV9LCJpbnB1dHMiOnsiZmVhdHVyZUlkcyI6WyJ4IiwieSJdfSwibW9kZWwiOnsiaGlkZGVuQWN0aXZhdGlvbiI6InRhbmgiLCJoaWRkZW5MYXllcnMiOls0LDRdLCJpbml0aWFsaXphdGlvbiI6InhhdmllciIsInNlZWQiOjQyfSwib2JqZWN0aXZlIjp7ImRhdGFMb3NzIjp7ImtpbmQiOiJiaW5hcnktY3Jvc3MtZW50cm9weS13aXRoLWxvZ2l0cyJ9LCJwZW5hbHR5Ijp7ImtpbmQiOiJub25lIn0sInJlZHVjdGlvbiI6Im1lYW4tcGVyLXNhbXBsZSJ9LCJ0YXNrIjp7ImRhdGFzZXQiOiJjaXJjbGUiLCJraW5kIjoiYmluYXJ5LWNsYXNzaWZpY2F0aW9uIn0sInRyYWluaW5nIjp7ImJhdGNoU2l6ZSI6MTAsImdyYWRpZW50Q2xpcHBpbmciOnsia2luZCI6Im5vbmUifSwibGVhcm5pbmdSYXRlIjowLjAzLCJvcHRpbWl6ZXIiOnsia2luZCI6InNnZCJ9LCJzY2hlZHVsZSI6eyJraW5kIjoiY29uc3RhbnQifX19LCJzY2hlbWFWZXJzaW9uIjoyLCJ2aWV3Ijp7ImRpc2NyZXRpemVPdXRwdXQiOmZhbHNlLCJzaG93VGVzdERhdGEiOmZhbHNlfX0');
    await ready(page);
    await lab(page, 'Setup');
    await expect(page.getByLabel('Learning rate', { exact: true })).toHaveValue('0.03');
    await expect(page.getByRole('combobox', { name: 'Optimizer', exact: true })).toHaveValue('sgd');
});

test('a run saved by 2.0 opens in the Lab and applies its own recipe', async ({ page }) => {
    // Written by the real 2.0 app: its default experiment, saved after two steps.
    const stored = readFileSync(new URL('./fixtures/saved-run-2.0.json', import.meta.url), 'utf8').trim();
    await page.addInitScript((value) => {
        if (localStorage.getItem('nn-playground-experiment-memory-v2') === null) localStorage.setItem('nn-playground-experiment-memory-v2', value);
    }, stored);
    await page.goto('./');
    await ready(page);
    await lab(page, 'Saved');
    const row = page.locator('.saved-runs tbody tr');
    await expect(row).toHaveCount(1);
    await expect(row).toContainText('Circle · 2-4-4-1 · SGD · step 2');
    expect(await page.evaluate(() => localStorage.getItem('nn-playground-experiment-memory-v2'))).toBe(stored);
    await row.locator('summary').click();
    await row.getByRole('button', { name: 'Apply saved recipe', exact: true }).click();
    const confirmation = page.getByRole('alertdialog', { name: 'Apply saved recipe', exact: true });
    await confirmation.getByRole('button', { name: 'Confirm', exact: true }).click();
    await expect(confirmation).toBeHidden();
    await lab(page, 'Setup');
    await expect(page.getByLabel('Learning rate', { exact: true })).toHaveValue('0.03');
    await expect(page.getByRole('combobox', { name: 'Optimizer', exact: true })).toHaveValue('sgd');
});
