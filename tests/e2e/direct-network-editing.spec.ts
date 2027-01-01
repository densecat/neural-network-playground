import process from 'node:process';
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { applySetup, lab, play, ready, setTheme, transport } from './atelier-helpers';

const layer = (page: Page, index: number, neurons: number) => page.getByRole('group', { name: `Hidden layer ${index}: ${neurons} neuron${neurons === 1 ? '' : 's'}`, exact: true });
const add = (page: Page, index: number) => page.getByRole('button', { name: `Add a neuron to hidden layer ${index}`, exact: true });
const remove = (page: Page, index: number) => page.getByRole('button', { name: `Remove a neuron from hidden layer ${index}`, exact: true });
const neurons = (page: Page, index: number) => page.locator(`[data-neuron-key^="${index}:"]`);
interface Recipe { task: { dataset: string }; data: { noise: number }; inputs: { featureIds: string[] }; model: { hiddenLayers: number[] } }
/** The whole recipe the address bar holds. */
const recipe = (page: Page) => page.evaluate(() => {
    const document = new URLSearchParams(location.hash.slice(1)).get('r');
    return document && (JSON.parse(atob(document.replaceAll('-', '+').replaceAll('_', '/'))) as { recipe: unknown }).recipe;
}) as Promise<Recipe | null>;
const layers = async (page: Page) => (await recipe(page))?.model.hiddenLayers;

const panel = (page: Page) => page.getByRole('region', { name: 'Change the experiment', exact: true });
const changeButton = (page: Page) => page.getByRole('button', { name: 'Change', exact: true });
const dots = (page: Page, name: string) => panel(page).getByRole('button', { name, exact: true });
const input = (page: Page, label: string) => panel(page).getByRole('button', { name: `Input ${label}`, exact: true });
const addLayer = (page: Page) => panel(page).getByRole('button', { name: 'Add a hidden layer', exact: true });
const removeLayer = (page: Page) => panel(page).getByRole('button', { name: 'Remove the last hidden layer', exact: true });
const undo = (page: Page) => page.getByRole('button', { name: 'Undo', exact: true });
const redo = (page: Page) => page.getByRole('button', { name: 'Redo', exact: true });
const slider = (page: Page) => panel(page).getByRole('slider', { name: 'Messiness' });
const heading = (page: Page) => page.getByRole('heading', { level: 1 });
const inputs = (page: Page) => neurons(page, 0);
const beliefPicture = (page: Page) => page.locator('.atelier-network-prediction canvas').first().evaluate((canvas: HTMLCanvasElement) => canvas.toDataURL());
const generation = async (page: Page) => Number(await transport(page).getAttribute('data-model-generation'));
const step = async (page: Page) => Number(await transport(page).getAttribute('data-model-step'));

function collectErrors(page: Page): string[] {
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });
    return errors;
}

async function load(page: Page, width = 1440, height = 900) {
    await page.setViewportSize({ width, height });
    await page.goto('./');
    await ready(page);
}

/** Opens the panel on the starting experiment, with an empty history and its recipe in the address. */
async function openPanel(page: Page, width?: number, height?: number) {
    await load(page, width, height);
    // The address holds no recipe until an edit. Switch an input on and off, then reload to forget the history.
    await changeButton(page).click();
    await input(page, 'X₁²').click();
    await expect(inputs(page)).toHaveCount(3);
    await input(page, 'X₁²').click();
    await expect.poll(async () => (await recipe(page))?.inputs.featureIds).toEqual(['x', 'y']);
    await page.reload();
    await ready(page);
    await changeButton(page).click();
    await expect(panel(page)).toBeVisible();
    return (await recipe(page))!;
}

test('one click adds or removes a neuron and starts the network over, paused', async ({ page }) => {
    await load(page);
    await page.getByRole('button', { name: 'Run one training step' }).click();
    await expect(transport(page)).toHaveAttribute('data-model-step', '1');
    await add(page, 1).click();
    await expect(neurons(page, 1)).toHaveCount(5);
    await expect(transport(page)).toHaveAttribute('data-model-step', '0');
    await expect(page.getByRole('status', { name: 'Layer size' })).toHaveText('Hidden layer 1 has 5 neurons');
    await remove(page, 2).click();
    await expect(neurons(page, 2)).toHaveCount(3);
    await expect(transport(page)).toHaveAttribute('data-status', 'idle');
    await expect.poll(() => layers(page)).toEqual([5, 3]);
});

test('a running network keeps running through an edit', async ({ page }) => {
    await load(page);
    await page.getByRole('button', { name: 'Play training', exact: true }).click();
    await expect.poll(async () => Number(await transport(page).getAttribute('data-model-step'))).toBeGreaterThan(50);
    const generation = Number(await transport(page).getAttribute('data-model-generation'));
    await add(page, 1).click();
    await expect.poll(async () => Number(await transport(page).getAttribute('data-model-generation'))).toBeGreaterThan(generation);
    await expect(transport(page)).toHaveAttribute('data-status', 'running');
    await expect.poll(async () => Number(await transport(page).getAttribute('data-model-step'))).toBeGreaterThan(50);
    await expect(layer(page, 1, 5)).toBeVisible();
});

for (const running of [false, true]) {
    test(`twenty fast clicks end on the last choice while ${running ? 'running' : 'paused'}`, async ({ page }) => {
        const errors: string[] = [];
        page.on('pageerror', (error) => errors.push(error.message));
        page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });
        await load(page);
        if (running) await page.getByRole('button', { name: 'Play training', exact: true }).click();
        // Real presses at one spot on each button, faster than the network can be rebuilt: +10, then −10, +3.
        const centre = async (button: ReturnType<typeof add>) => { const box = (await button.boundingBox())!; return [box.x + box.width / 2, box.y + box.height / 2] as const; };
        const plus = await centre(add(page, 1)), minus = await centre(remove(page, 1));
        for (let i = 0; i < 10; i++) await page.mouse.click(...plus);
        for (let i = 0; i < 7; i++) await page.mouse.click(...minus);
        for (let i = 0; i < 3; i++) await page.mouse.click(...plus);
        await expect(layer(page, 1, 10)).toBeVisible();
        await expect(neurons(page, 1)).toHaveCount(10);
        await expect.poll(() => layers(page)).toEqual([10, 4]);
        await expect(transport(page)).toHaveAttribute('data-status', running ? 'running' : 'idle');
        await expect(page.getByRole('alert')).toHaveCount(0);
        expect(errors).toEqual([]);
    });
}

test('the keyboard adds, removes and stops at the limits without losing focus', async ({ page }) => {
    await load(page);
    await add(page, 2).focus();
    for (let size = 5; size <= 16; size++) {
        await page.keyboard.press(size % 2 ? 'Enter' : 'Space');
        await expect(layer(page, 2, size)).toBeVisible();
    }
    await expect(add(page, 2)).toHaveAttribute('aria-disabled', 'true');
    await page.keyboard.press('Enter');
    await expect(add(page, 2)).toBeFocused();
    await expect(neurons(page, 2)).toHaveCount(16);
    // Space on the button is an edit, never the play shortcut.
    await expect(transport(page)).toHaveAttribute('data-status', 'idle');
    await page.keyboard.press('Shift+Tab');
    await expect(remove(page, 2)).toBeFocused();
    await page.keyboard.press('Enter');
    await expect(layer(page, 2, 15)).toBeVisible();
    await expect(remove(page, 2)).toBeFocused();
});

test('editing with a neuron selected leaves focus on the button', async ({ page }) => {
    await load(page);
    await page.locator('[data-neuron-key="1:0"]').click();
    await add(page, 1).focus();
    await page.keyboard.press('Enter');
    await expect(neurons(page, 1)).toHaveCount(5);
    await expect(add(page, 1)).toBeFocused();
});

for (const width of [1440, 390, 320]) {
    test(`buttons keep 44px, reach every layer and stay put in the largest network at ${width}px`, async ({ page }, info) => {
        await load(page, width, 844);
        await lab(page, 'Setup');
        const addLayer = page.getByRole('button', { name: '+ Add hidden layer' });
        while (await addLayer.isEnabled()) await addLayer.click();
        for (let index = 1; index <= 6; index++) await page.getByLabel(`Layer ${index} neurons`, { exact: true }).fill('16');
        await page.getByRole('button', { name: 'Apply changes', exact: true }).click();
        await expect(page.getByRole('button', { name: 'Cancel', exact: true })).toBeDisabled();
        await play(page);
        const plot = page.locator('.network-graph-plot');
        const buttons = page.locator('.layer-size button');
        await expect(buttons).toHaveCount(12);
        const boxes = await buttons.evaluateAll((nodes) => nodes.map((node) => node.getBoundingClientRect().toJSON() as DOMRect));
        boxes.forEach((a, i) => {
            expect(Math.min(a.width, a.height)).toBeGreaterThanOrEqual(44);
            boxes.slice(i + 1).forEach((b) => expect(Math.min(a.right, b.right) - Math.max(a.left, b.left) > 0.5
                && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 0.5).toBe(false));
        });
        // Tab reaches the far layer, which pans into view and stays there while it changes.
        await add(page, 5).focus();
        await page.keyboard.press('Tab');
        await expect(remove(page, 6)).toBeFocused();
        const inside = async () => {
            const [button, frame] = [(await remove(page, 6).boundingBox())!, (await plot.boundingBox())!];
            expect(button.x).toBeGreaterThanOrEqual(frame.x - 0.5);
            expect(button.x + button.width).toBeLessThanOrEqual(frame.x + frame.width + 0.5);
            return button.x;
        };
        await expect(async () => { await inside(); }).toPass({ timeout: 5_000 });
        const before = await inside();
        await page.keyboard.press('Enter');
        await expect(neurons(page, 6)).toHaveCount(15);
        await ready(page);
        expect(Math.abs(await inside() - before)).toBeLessThanOrEqual(1);
        await page.locator('.network-graph-container').screenshot({ path: info.outputPath(`largest-${width}.png`) });
    });
}

for (const decision of ['Stay', 'Discard changes', 'Apply changes'] as const) {
    test(`unapplied setup changes and a direct edit never lose each other: ${decision}`, async ({ page }) => {
        await load(page);
        await lab(page, 'Setup');
        const rate = page.getByLabel('Learning rate', { exact: true });
        await rate.fill('0.02');
        await add(page, 1).click();
        const dialog = page.getByRole('alertdialog');
        await dialog.getByRole('button', { name: decision, exact: true }).click();
        await expect(dialog).toBeHidden();
        await expect(layer(page, 1, decision === 'Stay' ? 4 : 5)).toBeVisible();
        await expect(rate).toHaveValue(decision === 'Discard changes' ? '0.01' : '0.02');
        await expect(page.getByLabel('Layer 1 neurons', { exact: true })).toHaveValue(decision === 'Stay' ? '4' : '5');
    });
}

test('a setup field that was changed and changed back does not hide a direct edit', async ({ page }) => {
    await load(page);
    await lab(page, 'Setup');
    const rate = page.getByLabel('Learning rate', { exact: true });
    await rate.fill('0.02');
    await rate.fill('0.01');
    await add(page, 1).click();
    await expect(page.getByLabel('Layer 1 neurons', { exact: true })).toHaveValue('5');
});

test('one click on a dot shape, an input or a layer changes the recipe and the picture, paused', async ({ page }) => {
    await openPanel(page);
    await page.getByRole('button', { name: 'Run one training step' }).click();
    await expect(transport(page)).toHaveAttribute('data-model-step', '1');
    const circle = await beliefPicture(page);
    await dots(page, 'XOR').click();
    await expect.poll(async () => (await recipe(page))!.task.dataset).toBe('xor');
    await expect(heading(page)).toHaveText('Can it match opposite corners?');
    await expect.poll(() => beliefPicture(page)).not.toBe(circle);
    await expect(transport(page)).toHaveAttribute('data-model-step', '0');
    await expect(transport(page)).toHaveAttribute('data-status', 'idle');
    await expect(inputs(page)).toHaveCount(2);
    await input(page, 'X₁²').click();
    await expect(inputs(page)).toHaveCount(3);
    await expect.poll(async () => (await recipe(page))!.inputs.featureIds.length).toBe(3);
    await addLayer(page).click();
    await expect(layer(page, 3, 4)).toBeVisible();
    await expect.poll(() => layers(page)).toEqual([4, 4, 4]);
    await expect(transport(page)).toHaveAttribute('data-model-step', '0');
    await expect(transport(page)).toHaveAttribute('data-status', 'idle');
});

test('training keeps running through Change panel edits', async ({ page }) => {
    await openPanel(page);
    await page.getByRole('button', { name: 'Play training', exact: true }).click();
    for (const button of [dots(page, 'XOR'), input(page, 'X₁²'), addLayer(page)]) {
        await expect.poll(() => step(page)).toBeGreaterThan(50);
        const before = await generation(page);
        await button.click();
        await expect.poll(() => generation(page)).toBeGreaterThan(before);
        await expect(transport(page)).toHaveAttribute('data-status', 'running');
        await expect.poll(() => step(page)).toBeGreaterThan(50);
    }
    await expect(heading(page)).toHaveText('Can it match opposite corners?');
    await expect.poll(() => layers(page)).toEqual([4, 4, 4]);
});

for (const running of [false, true]) {
    test(`twenty fast mixed clicks and twenty undos are exact while ${running ? 'running' : 'paused'}`, async ({ page }) => {
        const errors = collectErrors(page);
        const start = await openPanel(page);
        if (running) await page.getByRole('button', { name: 'Play training', exact: true }).click();
        const targets = {
            XOR: dots(page, 'XOR'), Spiral: dots(page, 'Spiral'), Moons: dots(page, 'Moons'),
            'X₁²': input(page, 'X₁²'), 'X₂²': input(page, 'X₂²'), '+': addLayer(page), '−': removeLayer(page),
        };
        const points = new Map<string, [number, number]>();
        for (const [name, button] of Object.entries(targets)) {
            const box = (await button.boundingBox())!;
            points.set(name, [box.x + box.width / 2, box.y + box.height / 2]);
        }
        const clicks = ['XOR', '+', 'X₁²', 'Spiral', '+', 'X₂²', '−', 'Moons', 'X₁²', '+',
            'XOR', '+', 'X₂²', 'Spiral', '−', 'X₁²', '+', 'Moons', 'X₂²', '+'] as const;
        for (const name of clicks) await page.mouse.click(...points.get(name)!);
        // Moons, both squares on, and 2 + 6 − 2 layers.
        await expect.poll(async () => {
            const now = (await recipe(page))!;
            return [now.task.dataset, now.inputs.featureIds.length, now.model.hiddenLayers];
        }).toEqual(['moons', 4, [4, 4, 4, 4, 4, 4]]);
        await expect(heading(page)).toHaveText('Can it part two moons?');
        await expect(inputs(page)).toHaveCount(4);
        const box = (await undo(page).boundingBox())!;
        for (let i = 0; i < 20; i++) await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
        await expect.poll(() => recipe(page)).toEqual(start);
        await expect(undo(page)).toHaveAttribute('aria-disabled', 'true');
        await expect(inputs(page)).toHaveCount(2);
        await expect(transport(page)).toHaveAttribute('data-status', running ? 'running' : 'idle');
        await expect(page.getByRole('alert')).toHaveCount(0);
        expect(errors).toEqual([]);
    });
}

test('Undo and Redo wait for the first edit, even with Change focused', async ({ page }) => {
    await load(page);
    await changeButton(page).focus();
    await page.keyboard.press('Enter');
    await expect(panel(page)).toBeVisible();
    await expect(undo(page)).toHaveCount(0);
    await expect(redo(page)).toHaveCount(0);
});

test('undo and redo work by button and keyboard, and focus stays when history ends', async ({ page }) => {
    const start = await openPanel(page);
    await dots(page, 'XOR').click();
    await expect.poll(async () => (await recipe(page))!.task.dataset).toBe('xor');
    const changed = await recipe(page);
    await undo(page).click();
    await expect.poll(() => recipe(page)).toEqual(start);
    await redo(page).click();
    await expect.poll(() => recipe(page)).toEqual(changed);
    for (const [back, forth] of [['Control+z', 'Control+Shift+Z'], ['Meta+z', 'Meta+Shift+Z'], ['Control+z', 'Control+y']]) {
        await page.keyboard.press(back);
        await expect.poll(() => recipe(page)).toEqual(start);
        await page.keyboard.press(forth);
        await expect.poll(() => recipe(page)).toEqual(changed);
    }
    await undo(page).focus();
    await page.keyboard.press('Enter');
    await expect.poll(() => recipe(page)).toEqual(start);
    await expect(undo(page)).toBeFocused();
    await expect(undo(page)).toHaveAttribute('aria-disabled', 'true');
    await page.keyboard.press('Enter');
    await expect(undo(page)).toBeFocused();
    await expect.poll(() => recipe(page)).toEqual(start);
});

test('the undo keys do nothing to the network from a Setup text field, and Apply ends the history', async ({ page }) => {
    await openPanel(page);
    await dots(page, 'XOR').click();
    await expect(undo(page)).toBeVisible();
    await lab(page, 'Setup');
    const rate = page.getByLabel('Learning rate', { exact: true });
    await rate.focus();
    const before = await generation(page);
    await page.keyboard.press('Control+z');
    await page.keyboard.press('Meta+z');
    await expect(heading(page)).toHaveText('Can it match opposite corners?');
    expect(await generation(page)).toBe(before);
    await rate.fill('0.02');
    await applySetup(page);
    await expect(undo(page)).toHaveCount(0);
    await expect(redo(page)).toHaveCount(0);
});

test('unapplied Setup changes are asked about before a panel edit or an undo', async ({ page }) => {
    const start = await openPanel(page);
    await dots(page, 'XOR').click();
    await expect(undo(page)).toBeVisible();
    await lab(page, 'Setup');
    const rate = page.getByLabel('Learning rate', { exact: true });
    await rate.fill('0.02');
    const dialog = page.getByRole('alertdialog');
    for (const button of [addLayer(page), undo(page)]) {
        await button.click();
        await dialog.getByRole('button', { name: 'Stay', exact: true }).click();
        await expect(dialog).toBeHidden();
        await expect(rate).toHaveValue('0.02');
        await expect(heading(page)).toHaveText('Can it match opposite corners?');
        await expect.poll(() => layers(page)).toEqual([4, 4]);
    }
    await undo(page).click();
    await dialog.getByRole('button', { name: 'Discard changes', exact: true }).click();
    await expect.poll(() => recipe(page)).toEqual(start);
    await expect(rate).toHaveValue('0.01');
});

test('messiness steps by keyboard, and a run of steps is one undo', async ({ page }) => {
    const start = await openPanel(page);
    await slider(page).focus();
    await page.keyboard.press('ArrowRight');
    await page.keyboard.press('ArrowRight');
    await expect.poll(async () => (await recipe(page))!.data.noise).toBe(10);
    await expect(slider(page)).toHaveAttribute('aria-valuetext', '10%');
    await expect(slider(page)).toBeFocused();
    await page.keyboard.press('Control+z');
    await expect.poll(() => recipe(page)).toEqual(start);
    await expect(undo(page)).toHaveAttribute('aria-disabled', 'true');
});

test('a mouse drag on messiness restarts the network once and is one undo', async ({ page }) => {
    const start = await openPanel(page);
    const before = await generation(page);
    await transport(page).evaluate((bar) => {
        const seen: string[] = [];
        (window as typeof window & { __generations?: string[] }).__generations = seen;
        new MutationObserver(() => { seen.push(bar.getAttribute('data-model-generation')!); })
            .observe(bar, { attributes: true, attributeFilter: ['data-model-generation'] });
    });
    const box = (await slider(page).boundingBox())!;
    const y = box.y + box.height / 2;
    await page.mouse.move(box.x + 4, y);
    await page.mouse.down();
    for (const part of [0.2, 0.4, 0.6, 0.8]) await page.mouse.move(box.x + box.width * part, y, { steps: 4 });
    // Nothing starts over until the slider is let go.
    expect(await generation(page)).toBe(before);
    expect((await recipe(page))!.data.noise).toBe(0);
    await page.mouse.up();
    await expect.poll(async () => (await recipe(page))!.data.noise).toBeGreaterThan(20);
    await expect.poll(() => generation(page)).toBeGreaterThan(before);
    await ready(page);
    const seen = await page.evaluate(() => (window as typeof window & { __generations?: string[] }).__generations!);
    expect(new Set(seen).size).toBe(1);
    await undo(page).click();
    await expect.poll(() => recipe(page)).toEqual(start);
    await expect(undo(page)).toHaveAttribute('aria-disabled', 'true');
});

test('the layer and input limits keep focus and do nothing', async ({ page }) => {
    await openPanel(page);
    const stays = async (button: ReturnType<typeof addLayer>) => {
        await expect(button).toHaveAttribute('aria-disabled', 'true');
        await ready(page);
        const before = [await recipe(page), await generation(page)];
        await page.keyboard.press('Enter');
        await page.keyboard.press('Space');
        await expect(button).toBeFocused();
        expect([await recipe(page), await generation(page)]).toEqual(before);
        await expect(transport(page)).toHaveAttribute('data-status', 'idle');
    };
    await removeLayer(page).focus();
    await page.keyboard.press('Enter');
    await expect.poll(() => layers(page)).toEqual([4]);
    await page.keyboard.press('Enter');
    await expect.poll(() => layers(page)).toEqual([]);
    await stays(removeLayer(page));
    await addLayer(page).focus();
    for (let count = 1; count <= 6; count++) {
        await page.keyboard.press('Enter');
        await expect.poll(async () => (await layers(page))!.length).toBe(count);
    }
    await stays(addLayer(page));
    await input(page, 'X₂').focus();
    await page.keyboard.press('Enter');
    await expect(inputs(page)).toHaveCount(1);
    await input(page, 'X₁').focus();
    await stays(input(page, 'X₁'));
});

for (const width of [1440, 768, 390, 320]) {
    test(`the Change panel stays usable beside the largest network at ${width}px`, async ({ page }, info) => {
        await load(page, width, 844);
        await lab(page, 'Setup');
        const more = page.getByRole('button', { name: '+ Add hidden layer' });
        while (await more.isEnabled()) await more.click();
        for (let index = 1; index <= 6; index++) await page.getByLabel(`Layer ${index} neurons`, { exact: true }).fill('16');
        await applySetup(page);
        await play(page);
        await changeButton(page).click();
        // An edit, so that Undo and Redo join the heading row.
        await dots(page, 'XOR').click();
        await expect(undo(page)).toBeVisible();
        await ready(page);
        const buttons = page.locator('.atelier-heading button, #change-panel button');
        // Change, Undo, Redo, 11 dot shapes, 7 inputs and 2 layer steps.
        await expect.poll(() => buttons.count()).toBeGreaterThanOrEqual(23);
        for (const button of await buttons.all()) {
            const { name, box, reachable } = await button.evaluate((node) => {
                node.scrollIntoView({ block: 'center', inline: 'center' });
                const box = node.getBoundingClientRect();
                const hit = document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2);
                return { name: node.getAttribute('aria-label') ?? node.textContent, box: box.toJSON() as DOMRect, reachable: node.contains(hit) };
            });
            expect(Math.min(box.width, box.height), `${name} size`).toBeGreaterThanOrEqual(43.99);
            expect(reachable, `${name} is covered or off screen`).toBe(true);
        }
        expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(0);
        await page.screenshot({ path: info.outputPath(`change-${width}.png`) });
    });
}

test('the keyboard opens Change, picks a tile and Escape returns to Change', async ({ page, browserName }) => {
    await load(page);
    // macOS WebKit needs Option-Tab to reach buttons.
    const tab = browserName === 'webkit' && process.platform === 'darwin' ? 'Alt+Tab' : 'Tab';
    await changeButton(page).focus();
    await page.keyboard.press('Enter');
    await expect(panel(page)).toBeVisible();
    await page.keyboard.press(tab);
    await expect(dots(page, 'Circle')).toBeFocused();
    await page.keyboard.press(tab);
    await expect(dots(page, 'XOR')).toBeFocused();
    await page.keyboard.press('Enter');
    await expect(heading(page)).toHaveText('Can it match opposite corners?');
    await expect(dots(page, 'XOR')).toBeFocused();
    await page.keyboard.press('Escape');
    await expect(panel(page)).toHaveCount(0);
    await expect(changeButton(page)).toBeFocused();
});

test.describe('on a touch phone', () => {
    test.use({ viewport: { width: 390, height: 844 }, hasTouch: true });
    test('a tap changes the dots and an input', async ({ page }) => {
        await page.goto('./');
        await ready(page);
        await changeButton(page).tap();
        await dots(page, 'Spiral').tap();
        await expect(heading(page)).toHaveText('Can it untangle a spiral?');
        await input(page, 'X₁²').tap();
        await expect(inputs(page)).toHaveCount(3);
        await expect.poll(async () => {
            const now = await recipe(page);
            return now && [now.task.dataset, now.inputs.featureIds.length];
        }).toEqual(['spiral', 3]);
    });
});

for (const width of [1440, 390]) {
    test(`the open Change panel has no serious Axe violations at ${width}px`, async ({ page }) => {
        const errors = collectErrors(page);
        await openPanel(page, width, 844);
        await addLayer(page).click();
        await expect(undo(page)).toBeVisible();
        await ready(page);
        for (const theme of ['light', 'dark'] as const) {
            await setTheme(page, theme);
            await expect(page.locator('html')).toHaveAttribute('data-theme', theme);
            await expect(panel(page)).toBeVisible();
            const results = await new AxeBuilder({ page }).analyze();
            expect(results.violations.filter(({ impact }) => impact === 'serious' || impact === 'critical')).toEqual([]);
        }
        expect(errors).toEqual([]);
    });
}
