import { expect, test } from '@playwright/test';
import { menu, ready, transport } from './atelier-helpers';

test('following the spiral lesson to its last step solves the spiral', async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('./');
    await ready(page);
    await menu(page, 'Lessons');
    await page.getByRole('button', { name: /Spiral Needs Depth/ }).click();
    await page.getByRole('button', { name: 'Start lesson and reset' }).click();

    const lesson = page.getByRole('complementary', { name: 'Guided lesson mode' });
    for (let step = 1; step < 4; step++) {
        await expect(lesson).toContainText(`Step ${step} of 4`);
        await lesson.getByRole('button', { name: 'Next lesson step' }).click();
    }
    await expect(lesson).toContainText('until the status line says Got it.');
    await ready(page);

    await page.getByRole('button', { name: 'Play training', exact: true }).click();
    const status = page.locator('.atelier-learning-status');
    await expect(status).toHaveText('Got it.', { timeout: 30_000 });
    expect(Number(await transport(page).getAttribute('data-model-step'))).toBeLessThan(3_000);
    await page.screenshot({ path: test.info().outputPath('solved.png') });
});
