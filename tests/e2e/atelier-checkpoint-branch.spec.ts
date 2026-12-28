import { expect, test } from '@playwright/test';
import { expectEvidence, lab, learning, ready, transport } from './atelier-helpers';

test('a bounded checkpoint branch preserves the previous live model for restore', async ({ page }) => {
    await page.goto('./');
    await ready(page);
    await learning(page);
    const training = transport(page);
    await training.getByRole('button', { name: 'Run one training step', exact: true }).click();
    await expectEvidence(page, 1);

    await lab(page, 'Saved');
    const panel = page.getByRole('tabpanel', { name: 'Saved', exact: true });
    const timeline = panel.getByRole('slider', { name: 'Checkpoint timeline', exact: true });
    await timeline.press('Home');
    await expect(timeline).toHaveAttribute('aria-valuetext', 'Step 0');
    await panel.getByLabel('Optimizer steps for this branch', { exact: true }).fill('2');
    await panel.getByRole('button', { name: 'Branch from checkpoint', exact: true }).click();
    await expect(panel).toContainText('Branched from Step 0. Previous live model saved at Step 1.');
    await learning(page);
    await expectEvidence(page, 0);

    await training.getByRole('button', { name: 'Play training', exact: true }).click();
    await expect(training).toHaveAttribute('data-status', 'paused');
    await expectEvidence(page, 2);
    await expect(training.getByRole('status')).toContainText('Branch finished');

    await lab(page, 'Saved');
    await timeline.press('Home');
    await expect(timeline).toHaveAttribute('aria-valuetext', 'Step 0');
    await panel.getByRole('button', { name: 'Select previous live checkpoint', exact: true }).click();
    await expect(timeline).toHaveAttribute('aria-valuetext', 'Step 1');
    await panel.getByRole('button', { name: 'Restore Step 1', exact: true }).click();
    await expect(panel).toContainText('Restored checkpoint');
    await learning(page);
    await expectEvidence(page, 1);
    await expect(training.getByRole('button', { name: 'Play training', exact: true })).toBeEnabled();
});
