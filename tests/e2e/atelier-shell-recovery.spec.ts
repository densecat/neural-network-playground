import { expect, test } from '@playwright/test';
import { identity, lab, play, ready, transport } from './atelier-helpers';

type CommitCounts = { shell: number; graph: number; transport: number };
type ProfileWindow = Window & { atelierCommitCounts: CommitCounts };

test('a rejected Saved runs chunk leaves navigation and the live model available', async ({ page }) => {
    let failures = 0;
    await page.route(/\/WorkspaceUtilities-[^/]+\.js$/, (route) => {
        failures++;
        return route.abort('failed');
    });
    await page.goto('./');
    await ready(page);
    await page.getByRole('button', { name: 'Run one training step' }).click();
    await expect(transport(page)).toHaveAttribute('data-model-step', '1');
    const before = await identity(page);

    await lab(page, 'Saved');
    await expect(page.getByRole('heading', { name: 'Saved runs unavailable' })).toBeVisible();
    await expect(page.getByText(/The code for this view could not be loaded/)).toBeVisible();
    expect(failures).toBeGreaterThan(0);
    await expect(page.getByRole('button', { name: 'Try again', exact: true })).toHaveCount(0);

    await play(page);
    expect(await identity(page)).toEqual(before);
    await page.getByRole('button', { name: 'Run one training step' }).click();
    await expect(transport(page)).toHaveAttribute('data-model-step', '2');
    await expect(transport(page)).toHaveAttribute('data-model-generation', before.generation!);
});

test('slow worker startup reserves plot space while stopped controls wait for the dataset', async ({ page }) => {
    let release!: () => void;
    const waitForRelease = new Promise<void>((resolve) => { release = resolve; });
    const worker = /\/training\.worker-[^/]+\.js$/;
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.route(worker, async (route) => {
        await waitForRelease;
        await route.continue();
    });
    try {
        await page.goto('./', { waitUntil: 'domcontentloaded' });
        await expect(page.getByRole('button', { name: 'Play training', exact: true })).toBeDisabled();
        await expect(transport(page)).toContainText('Preparing the model and dataset…');
        const dataPlot = page.locator('.atelier-network-data .atelier-data-plot');
        const predictionPlot = page.locator('.atelier-network-prediction .decision-boundary');
        await expect(dataPlot).toHaveText('Loading dataset…');
        await expect(predictionPlot).toHaveText('Loading dataset…');
        const reserved = await Promise.all([dataPlot.boundingBox(), predictionPlot.boundingBox()]);
        expect(reserved.every((box) => box && box.width > 100 && box.height > 100)).toBe(true);
        release();
        await ready(page);
        await expect(transport(page)).toContainText('Ready');
        await expect(predictionPlot.locator('canvas')).toBeVisible();
        const plotted = await Promise.all([dataPlot.boundingBox(), predictionPlot.boundingBox()]);
        for (const [index, box] of plotted.entries()) {
            expect(Math.abs(box!.height - reserved[index]!.height)).toBeLessThanOrEqual(1);
        }
    } finally {
        release();
    }
});

test('Play places its pictures by width, in the same visual and keyboard order', async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('./');
    await ready(page);
    const layout = page.locator('.atelier-network');
    const boxes = async () => Promise.all((await layout.locator('> section').all()).map(async (part) => (await part.boundingBox())!));
    await expect(layout).toHaveAttribute('data-layout', 'wide');
    await expect(layout.locator('h2')).toHaveText(['The dots', 'What it believes']);
    const [dots, network, belief] = await boxes();
    expect(dots.x + dots.width).toBeLessThanOrEqual(network.x);
    expect(network.x + network.width).toBeLessThanOrEqual(belief.x);
    // The network is the largest thing on the screen.
    expect(network.width * network.height).toBeGreaterThan(2 * Math.max(dots.width * dots.height, belief.width * belief.height));
    for (const width of [1199, 1024, 768]) {
        await page.setViewportSize({ width, height: 900 });
        await expect(layout).toHaveAttribute('data-layout', 'stacked');
        await expect(layout.locator('> section')).toHaveCount(2);
        const [model, prediction] = await boxes();
        expect(model.x + model.width, `${width}px`).toBeLessThanOrEqual(prediction.x);
    }
    await page.setViewportSize({ width: 740, height: 900 });
    await expect(layout).toHaveAttribute('data-layout', 'compact');
    const [prediction, model] = await boxes();
    expect(prediction.y + prediction.height).toBeLessThanOrEqual(model.y);
    await expect(page.getByRole('button', { name: 'Input 1', exact: false }).first()).toBeVisible();
});

test('a run is saved from the Lab without touching the model', async ({ page }) => {
    await page.goto('./');
    await ready(page);
    await page.getByRole('button', { name: 'Run one training step' }).click();
    await expect(transport(page)).toHaveAttribute('data-model-step', '1');
    const before = await identity(page);
    await lab(page, 'Saved');
    const name = page.getByRole('textbox', { name: 'Run name' });
    await name.fill('Half a name');
    // A typed name survives looking elsewhere.
    await lab(page, 'Numbers');
    await lab(page, 'Saved');
    await expect(name).toHaveValue('Half a name');
    await page.getByRole('button', { name: 'Save current run', exact: true }).click();
    await expect(page.getByRole('article', { name: 'Half a name', exact: true })).toBeVisible();
    expect(await identity(page)).toEqual(before);
});

test('seeded training commits the graph only while it is shown and keeps the shell idle', async ({ page }, info) => {
    await page.addInitScript(() => {
        type Fiber = { stateNode?: unknown; child: Fiber | null; sibling: Fiber | null; return: Fiber | null; flags: number };
        const measuredWindow = window as ProfileWindow & { __REACT_DEVTOOLS_GLOBAL_HOOK__?: unknown };
        const previous: Partial<Record<keyof CommitCounts, Fiber>> = {};
        const targets = { shell: 'atelier', graph: 'network-graph-container', transport: 'play-bar' } as const;
        measuredWindow.atelierCommitCounts = { shell: 0, graph: 0, transport: 0 };
        // React 19 marks a component that rendered with the PerformedWork flag.
        // Read fresh profiler commits through the DevTools hook in this test only.
        measuredWindow.__REACT_DEVTOOLS_GLOBAL_HOOK__ = {
            supportsFiber: true,
            inject: () => 1,
            onCommitFiberRoot: (_id: number, root: { current: Fiber }) => {
                const visit = (node: Fiber | null) => {
                    for (let fiber = node; fiber; fiber = fiber.sibling) {
                        if (fiber.stateNode instanceof HTMLElement && fiber.return) {
                            const label = (Object.keys(targets) as (keyof CommitCounts)[]).find((key) => (fiber!.stateNode as HTMLElement).classList.contains(targets[key]));
                            if (label) {
                                const component = fiber.return;
                                if (component !== previous[label] && (component.flags & 1)) measuredWindow.atelierCommitCounts[label]++;
                                previous[label] = component;
                            }
                        }
                        if (fiber.child) visit(fiber.child);
                    }
                };
                visit(root.current);
            },
        };
    });
    await page.setViewportSize({ width: 1024, height: 900 });
    await page.goto('./');
    await ready(page);
    await page.getByRole('combobox', { name: 'Steps per frame' }).selectOption('1');
    await page.getByRole('button', { name: 'Play training', exact: true }).click();
    const sample = async () => {
        await page.evaluate(() => { (window as ProfileWindow).atelierCommitCounts = { shell: 0, graph: 0, transport: 0 }; });
        const step = Number(await transport(page).getAttribute('data-model-step'));
        await expect.poll(async () => Number(await transport(page).getAttribute('data-model-step'))).toBeGreaterThan(step + 15);
        return page.evaluate(() => (window as ProfileWindow).atelierCommitCounts);
    };
    const network = await sample();
    await lab(page, 'Saved');
    await expect(page.getByRole('button', { name: 'Save current run', exact: true })).toBeVisible();
    const savedRuns = await sample();

    await info.attach('react-commit-counts', { body: JSON.stringify({ network, savedRuns }, null, 2), contentType: 'application/json' });
    expect(network.graph).toBeGreaterThan(0);
    expect(network.shell).toBe(0);
    expect(savedRuns.graph).toBe(0);
    expect(savedRuns.shell).toBe(0);
    expect(savedRuns.transport).toBeGreaterThan(0);
});
