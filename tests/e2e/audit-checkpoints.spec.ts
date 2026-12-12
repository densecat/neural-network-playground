import { expect, test, type Page } from '@playwright/test';
import { currentRun, expectEvidence, identity, learning, ready, transport } from './atelier-helpers';
import { arm, drain, held, observeStream } from './audit-worker-stream';

const button = (page: Page, name: string) => page.getByRole('button', { name, exact: true });
const dialog = (page: Page) => page.getByRole('dialog', { name: 'Session checkpoints' });
const timeline = (page: Page) => dialog(page).getByRole('slider', { name: 'Checkpoint timeline' });
const close = (page: Page) => button(page, 'Close Session checkpoints').click();
const step = (page: Page) => button(page, 'Run one training step');
const play = (page: Page) => button(page, 'Play training');
const modelStep = async (page: Page) => Number(await transport(page).getAttribute('data-model-step'));

async function openFirst(page: Page) {
    await button(page, 'Checkpoints').click();
    await timeline(page).press('Home');
    await expect(timeline(page)).toHaveAttribute('aria-valuetext', 'Step 0');
}

async function branch(page: Page, budget: number, start = 0) {
    await dialog(page).getByLabel('Optimizer steps for this branch').fill(String(budget));
    await button(page, 'Branch from checkpoint').click();
    await expect(dialog(page)).toContainText(`Play to train through step ${start + budget}.`);
}

async function advance(page: Page, to: number) {
    await step(page).click();
    await expectEvidence(page, to);
}

async function verifyStop(page: Page) {
    const stops = await page.evaluate(() => window.streamProbe.stops);
    await button(page, 'Pause training').click();
    await expect(transport(page)).toHaveAttribute('data-status', 'paused');
    // A UI label alone can report "Paused manually" on a still-running worker.
    await expect.poll(() => page.evaluate(() => window.streamProbe.stops)).toBe(stops + 1);
    const stopped = await modelStep(page);
    await expectEvidence(page, stopped);
    await advance(page, stopped + 1);
}

test.beforeEach(async ({ page }) => {
    await observeStream(page);
    await page.goto('./');
    await ready(page);
    await learning(page);
});

test('an equal-step previous checkpoint is not the branch endpoint until training finishes', async ({ page }) => {
    await advance(page, 1);
    await openFirst(page);
    await branch(page, 1);
    const endpoint = button(page, 'Select branch endpoint');
    await expect(endpoint).toHaveCount(0);
    await close(page);
    await play(page).click();
    await expectEvidence(page, 1);
    await expect(transport(page).getByRole('status')).toContainText('Branch finished');
    await openFirst(page);
    await endpoint.click();
    await expect(timeline(page)).toHaveAttribute('aria-valuetext', 'Step 1');
    await expect(button(page, 'Select previous live checkpoint')).toBeEnabled();
});

test('controlled: a pre-restore batch cannot reappear on the restored initial evaluation', async ({ page }) => {
    await arm(page, 'step-batch');
    await advance(page, 1);
    await held(page);
    await openFirst(page);
    await button(page, 'Restore Step 0').click();
    await expect(dialog(page)).toContainText('Restored checkpoint');
    await close(page);
    await expectEvidence(page, 0);
    const restored = await identity(page);
    await drain(page);
    expect(await identity(page)).toEqual(restored);
    await expect(currentRun(page)).toContainText('No batch trend');
    await advance(page, 1);
    await expect(currentRun(page)).toContainText('Batch trend through step 1');
});

for (const action of ['restore', 'branch', 'reset'] as const) {
    test(`controlled: late branch completion cannot undo ${action} or prevent a real pause`, async ({ page }) => {
        for (let n = 1; n <= 3; n++) await advance(page, n);
        await openFirst(page);
        await branch(page, 1);
        await close(page);
        await expectEvidence(page, 0);
        const previous = await identity(page);
        await arm(page, 'terminal');
        await advance(page, 1);
        await held(page);

        if (action === 'reset') {
            await button(page, 'Reset training').click();
            await ready(page);
            await expectEvidence(page, 0);
            expect((await identity(page)).generation).not.toBe(previous.generation);
        } else {
            await openFirst(page);
            await button(page, 'Select previous live checkpoint').click();
            await expect(timeline(page)).toHaveAttribute('aria-valuetext', 'Step 3');
            if (action === 'branch') await branch(page, 5000, 3);
            else {
                await button(page, 'Restore Step 3').click();
                await expect(dialog(page)).toContainText('Restored checkpoint');
            }
            await close(page);
            await expectEvidence(page, 3);
            expect((await identity(page)).generation).toBe(previous.generation);
        }
        if (action === 'restore') {
            // Draining before Play used to disable both controls until the next restore.
            await drain(page);
            await expect(step(page)).toBeEnabled();
            await expect(play(page)).toBeEnabled();
            await advance(page, 4);
        }
        const before = await modelStep(page);
        await play(page).click();
        if (action !== 'restore') {
            // The old terminal status and new Running status share a port.
            await page.waitForFunction(() => window.streamProbe.starts === 1);
            await drain(page);
        }
        await expect.poll(() => modelStep(page)).toBeGreaterThan(before);
        await verifyStop(page);
    });
}

test('controlled: Play pressed before Pause acknowledgement resumes without a second click', async ({ page }) => {
    await play(page).click();
    await expect.poll(() => modelStep(page)).toBeGreaterThan(0);
    await arm(page, 'manual');
    await button(page, 'Pause training').click();
    await held(page);
    const before = await modelStep(page);
    await play(page).click();
    await drain(page);
    await expect.poll(() => modelStep(page)).toBeGreaterThan(before);
    await expect(transport(page)).toHaveAttribute('data-status', 'running');
    await verifyStop(page);
});
