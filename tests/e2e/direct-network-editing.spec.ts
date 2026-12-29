import { expect, test, type Page } from '@playwright/test';
import { lab, play, ready, transport } from './atelier-helpers';

const layer = (page: Page, index: number, neurons: number) => page.getByRole('group', { name: `Hidden layer ${index}: ${neurons} neuron${neurons === 1 ? '' : 's'}`, exact: true });
const add = (page: Page, index: number) => page.getByRole('button', { name: `Add a neuron to hidden layer ${index}`, exact: true });
const remove = (page: Page, index: number) => page.getByRole('button', { name: `Remove a neuron from hidden layer ${index}`, exact: true });
const neurons = (page: Page, index: number) => page.locator(`[data-neuron-key^="${index}:"]`);
const layers = (page: Page) => page.evaluate(() => {
    const document = new URLSearchParams(location.hash.slice(1)).get('r');
    return document && (JSON.parse(atob(document.replaceAll('-', '+').replaceAll('_', '/'))) as { recipe: { model: { hiddenLayers: number[] } } }).recipe.model.hiddenLayers;
});

async function load(page: Page, width = 1440, height = 900) {
    await page.setViewportSize({ width, height });
    await page.goto('./');
    await ready(page);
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
