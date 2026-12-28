import { expect, test, type Page } from '@playwright/test';
import { applyPreset, lab, play, ready, transport } from './atelier-helpers';

const SPIRAL = 'Spiral with Deeper Network';

async function load(page: Page, width: number, height = 900) {
    await page.setViewportSize({ width, height });
    await page.goto('./');
    await ready(page);
}

async function applyLargestNetwork(page: Page) {
    await lab(page, 'Setup');
    const add = page.getByRole('button', { name: '+ Add hidden layer' });
    while (await add.isEnabled()) await add.click();
    for (let layer = 1; layer <= 6; layer++) await page.getByLabel(`Layer ${layer} neurons`, { exact: true }).fill('16');
    await page.getByRole('button', { name: 'Apply changes', exact: true }).click();
    await expect(page.getByRole('button', { name: 'Cancel', exact: true })).toBeDisabled();
    await ready(page);
}

test('the wheel scrolls the page once a large graph cannot zoom out further', async ({ page }) => {
    await load(page, 1024, 768);
    await applyLargestNetwork(page);
    await play(page);
    const plot = page.locator('.network-graph-plot');
    await plot.evaluate((element) => element.scrollIntoView({ block: 'start' }));
    const node = page.locator('[data-neuron-key="0:0"]');
    const gap = async () => (await page.locator('[data-neuron-key="0:1"]').boundingBox())!.y - (await node.boundingBox())!.y;
    const start = { gap: await gap() };
    const before = await page.evaluate(() => window.scrollY);
    const box = (await plot.boundingBox())!;
    await page.mouse.move(box.x + 4, 300);
    await page.mouse.wheel(0, -100);
    await expect.poll(gap).toBeGreaterThan(start.gap);
    for (let i = 0; i < 6; i++) { await page.mouse.wheel(0, 100); await page.waitForTimeout(50); }
    // Zoomed out as far as it goes, then handed over to the page.
    expect(await gap()).toBeCloseTo(start.gap, 1);
    await expect.poll(() => page.evaluate(() => window.scrollY)).toBeGreaterThan(before + 50);
});

/** Neuron targets relative to the plot that clips them. */
function measure(page: Page) {
    return page.locator('.network-graph-plot').evaluate((plot) => {
        const bounds = plot.getBoundingClientRect();
        const nodes = [...plot.querySelectorAll<HTMLElement>('[data-neuron-key]')].map((node) => {
            const rect = node.getBoundingClientRect();
            return {
                key: node.dataset.neuronKey!,
                left: rect.left - bounds.left, top: rect.top - bounds.top,
                right: rect.right - bounds.left, bottom: rect.bottom - bounds.top,
                size: Math.min(rect.width, rect.height),
            };
        });
        return {
            width: bounds.width, height: bounds.height, nodes,
        };
    });
}
type Graph = Awaited<ReturnType<typeof measure>>;

const cutVertically = (graph: Graph) => graph.nodes.filter((n) => n.top < -0.5 || n.bottom > graph.height + 0.5).map((n) => n.key);
const cutHorizontally = (graph: Graph) => graph.nodes.filter((n) => n.left < -0.5 || n.right > graph.width + 0.5).map((n) => n.key);

/** Waits for the refit that follows a measurement, then returns the settled graph. */
async function settled(page: Page): Promise<Graph> {
    let previous = '';
    await expect.poll(async () => {
        const next = JSON.stringify(await measure(page));
        const same = next === previous;
        previous = next;
        return same;
    }, { intervals: [150] }).toBe(true);
    return JSON.parse(previous) as Graph;
}

async function expectWhole(page: Page, info: string) {
    const graph = await settled(page);
    expect(graph.nodes.length, info).toBeGreaterThan(0);
    expect(cutVertically(graph), `${info}: cut vertically`).toEqual([]);
    expect(cutHorizontally(graph), `${info}: cut horizontally`).toEqual([]);
    for (const node of graph.nodes) expect(node.size, `${info}: ${node.key} target`).toBeGreaterThanOrEqual(44 - 0.01);
    return graph;
}

for (const width of [1440, 768, 390]) {
    test(`default and Spiral networks show every neuron at ${width}px`, async ({ page }, info) => {
        await load(page, width);
        for (const name of ['default', 'spiral'] as const) {
            if (name === 'spiral') { await applyPreset(page, SPIRAL); await play(page); }
            const graph = await expectWhole(page, `${name} ${width}`);
            await info.attach(`${name}-${width}`, { body: JSON.stringify({ ...graph, nodes: graph.nodes.length }), contentType: 'application/json' });
            await page.locator('.network-graph-container').screenshot({ path: info.outputPath(`${name}-${width}.png`) });
        }
    });
}

test('an untouched graph refits from desktop to phone and back', async ({ page }) => {
    await load(page, 1440);
    await applyPreset(page, SPIRAL);
    await play(page);
    // Retry each whole check: on a slow machine the old view can hold still long enough to look settled.
    let desktop!: Graph;
    await expect(async () => {
        desktop = await expectWhole(page, 'desktop');
        const left = Math.min(...desktop.nodes.map((node) => node.left));
        const right = Math.max(...desktop.nodes.map((node) => node.right));
        expect(Math.abs(left - (desktop.width - right)), 'centred').toBeLessThanOrEqual(1);
    }).toPass({ timeout: 10_000 });
    await page.setViewportSize({ width: 390, height: 844 });
    await expect(async () => {
        const phone = await expectWhole(page, 'phone');
        expect(phone.width).toBeLessThan(desktop.width);
    }).toPass({ timeout: 10_000 });
    await page.setViewportSize({ width: 1440, height: 900 });
    await expect(async () => {
        const back = await expectWhole(page, 'desktop again');
        expect(back.nodes.length).toBe(desktop.nodes.length);
        back.nodes.forEach((node, i) => {
            expect(Math.abs(node.left - desktop.nodes[i].left)).toBeLessThanOrEqual(1);
            expect(Math.abs(node.top - desktop.nodes[i].top)).toBeLessThanOrEqual(1);
        });
    }).toPass({ timeout: 10_000 });
});

test('zoom buttons appear once needed, and Fit restores the whole network', async ({ page }) => {
    await load(page, 1440);
    const zoomIn = page.getByRole('button', { name: 'Zoom in graph' });
    await expect(zoomIn).toHaveCount(0);
    const plot = page.locator('.network-graph-plot');
    const box = (await plot.boundingBox())!;
    await page.mouse.move(box.x + box.width / 2, box.y + 8);
    await page.mouse.wheel(0, -100);
    await zoomIn.click();
    const spread = (graph: Graph) => Math.max(...graph.nodes.map((node) => node.left)) - Math.min(...graph.nodes.map((node) => node.left));
    // A manual zoom survives a resize.
    await page.setViewportSize({ width: 1300, height: 900 });
    const kept = spread(await settled(page));
    await page.getByRole('button', { name: 'Fit graph to view' }).click();
    expect(kept).toBeGreaterThan(1.1 * spread(await expectWhole(page, 'after Fit')));
    await expect(zoomIn).toHaveCount(0);
});

for (const width of [1440, 390]) {
    test(`the largest network stays reachable at ${width}px`, async ({ page }, info) => {
        await load(page, width);
        await applyLargestNetwork(page);
        await play(page);
        const graph = await settled(page);
        expect(graph.nodes.length).toBe(2 + 6 * 16 + 1);
        expect(cutVertically(graph)).toEqual([]);
        for (const node of graph.nodes) expect(node.size).toBeGreaterThanOrEqual(44 - 0.01);
        expect(cutHorizontally(graph).filter((key) => key.startsWith('0:')), 'input layer visible').toEqual([]);
        await page.locator('.network-graph-container').screenshot({ path: info.outputPath(`largest-${width}.png`) });
        if (cutHorizontally(graph).length > 0) await expect(page.locator('.network-graph-more')).toBeVisible();

        // The far layer can be reached by dragging the background sideways.
        const plot = page.locator('.network-graph-plot');
        await plot.scrollIntoViewIfNeeded();
        const output = page.locator('[data-neuron-key="7:0"]');
        for (let i = 0; i < 8 && cutHorizontally(await measure(page)).includes('7:0'); i++) {
            const box = (await plot.boundingBox())!;
            const y = Math.max(box.y, 0) + 8;
            await page.mouse.move(box.x + box.width - 8, y);
            await page.mouse.down();
            await page.mouse.move(box.x + 8, y, { steps: 5 });
            await page.mouse.up();
        }
        expect(cutHorizontally(await measure(page))).not.toContain('7:0');
        await expect(output).toBeVisible();
    });
}

test('training does not move a graph that grew for its topology', async ({ page }) => {
    await load(page, 390, 844);
    await applyPreset(page, SPIRAL);
    await play(page);
    const before = await expectWhole(page, 'before');
    const frame = page.locator('.network-graph-container');
    const size = await frame.boundingBox();
    await page.getByRole('combobox', { name: 'Steps per frame' }).selectOption('50');
    await page.getByRole('button', { name: 'Play training', exact: true }).click();
    await expect.poll(async () => Number(await transport(page).getAttribute('data-model-step'))).toBeGreaterThan(300);
    await page.getByRole('button', { name: 'Pause training', exact: true }).click();
    const after = await settled(page);
    expect(after.nodes).toEqual(before.nodes);
    expect((await frame.boundingBox())!.height).toBe(size!.height);
});
