import { expect, test } from '@playwright/test';
import { currentRun, expectEvidence, identity, learning, ready, transport } from './atelier-helpers';

test('an evaluated starting model is not trained, and manual Step has already begun training', async ({ page }) => {
    await page.goto('./');
    await ready(page);
    await learning(page);
    const run = currentRun(page);
    const controls = transport(page);
    const initial = async () => {
        await expectEvidence(page, 0);
        await expect(run).toContainText('Initial evaluation');
        await expect(run).not.toContainText('Trained snapshot');
        await expect(controls.getByRole('status')).toContainText('Ready · choose Play to begin');
    };
    await initial();
    const before = await identity(page);
    await controls.getByRole('button', { name: 'Run one training step' }).click();
    await expectEvidence(page, 1);
    await expect(run).toContainText('Trained snapshot');
    await expect(controls.getByRole('status')).toContainText('Ready · choose Play to continue');
    await controls.getByRole('button', { name: 'Reset training' }).click();
    await expect(controls).not.toHaveAttribute('data-model-generation', before.generation!);
    await ready(page);
    await initial();
});
