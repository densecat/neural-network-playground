import { expect, test, type Page } from '@playwright/test';
import { applyPreset, identity, learning, ready, transport } from './atelier-helpers';
import { arm, drain, held, observeStream } from './audit-worker-stream';

const network = (page: Page) => page.getByRole('tablist', { name: 'Experiment workspace' })
    .getByRole('tab', { name: 'Network', exact: true });
const pause = (page: Page) => transport(page).getByRole('button', { name: 'Pause training' });

async function startWithoutPlots(page: Page) {
    await page.goto('./');
    await ready(page);
    await applyPreset(page, 'Three-Class Softmax Lab');
    await learning(page);
    const previous = await identity(page);
    await transport(page).getByRole('button', { name: 'Reset training' }).click();
    await expect(transport(page)).not.toHaveAttribute('data-model-generation', previous.generation!);
    await ready(page);
    await expect(transport(page)).toHaveAttribute('data-model-step', '0');
}

test.use({ viewport: { width: 1440, height: 1000 }, contextOptions: { reducedMotion: 'reduce' } });

for (const timing of ['rapid clicks', 'controlled: pause on first plot request']) {
    test(`Network → Pause retains all newly requested plots (${timing})`, async ({ page }) => {
        await startWithoutPlots(page);
        const before = await identity(page);
        await transport(page).getByRole('button', { name: 'Play training' }).click();
        await expect(transport(page)).toHaveAttribute('data-model-step', /^[1-9]\d*$/);
        if (timing === 'rapid clicks') {
            // Real pointer input, no instrumentation or waits between commands.
            const [tab, button] = await Promise.all([network(page).boundingBox(), pause(page).boundingBox()]);
            if (!tab || !button) throw new Error('Expected visible Network and Pause controls');
            await page.mouse.click(tab.x + tab.width / 2, tab.y + tab.height / 2);
            await page.mouse.click(button.x + button.width / 2, button.y + button.height / 2);
        } else {
            // Force the order even when the host can finish a plot before the next native click.
            await page.evaluate(() => {
                const original = MessagePort.prototype.postMessage;
                MessagePort.prototype.postMessage = function (message, ...args) {
                    Reflect.apply(original, this, [message, ...args]);
                    if (message?.type === 'updateDemand' && message.demand.needNeuronGrids) {
                        MessagePort.prototype.postMessage = original;
                        queueMicrotask(() => document.querySelector<HTMLButtonElement>('[aria-label="Pause training"]')?.click());
                    }
                };
            });
            await network(page).click();
        }
        await expect(network(page)).toHaveAttribute('aria-selected', 'true');
        await expect(transport(page)).toHaveAttribute('data-status', 'paused');
        const neurons = page.getByRole('group', { name: 'Select a neuron' });
        await expect(neurons.getByRole('button', { name: /^Output/ })).toHaveCount(3);
        const count = await neurons.getByRole('button', { name: /^(Hidden|Output)/ }).count();
        expect(count).toBeGreaterThan(3);
        await expect(neurons.locator('button[data-grid-available="true"]')).toHaveCount(count);
        await expect(page.locator('.atelier-artifact-step')).toContainText(/Grid at step \d+/);
        const stopped = await identity(page);
        expect(stopped.generation).toBe(before.generation);
        await expect(page.locator('.atelier-evaluation-step')).toHaveText(stopped.step!);
    });
}

test('controlled: a late initial plot cannot roll back a completed Step or consume the next frame', async ({ page }) => {
    await observeStream(page);
    await startWithoutPlots(page);
    await arm(page, 'initial-plots');
    await network(page).click();
    await held(page);
    const step = transport(page).getByRole('button', { name: 'Run one training step' });
    const match = async (n: number) => {
        await expect(transport(page)).toHaveAttribute('data-model-step', String(n));
        await expect(page.locator('.atelier-evaluation-step')).toHaveText(String(n));
        await expect(page.locator('.atelier-artifact-step')).toContainText(`Grid at step ${n}`);
        await expect(page.locator('.precision-selection-basis'))
            .toContainText(`Weights at step ${n}; activation grid at step ${n}.`);
    };
    await step.click();
    await page.getByRole('button', { name: 'Hidden 1, Neuron 1', exact: true }).press('Enter');
    await match(1);
    const before = await identity(page);
    await drain(page);
    expect(await identity(page)).toEqual(before);
    await match(1);
    await step.click();
    await match(2);
});
