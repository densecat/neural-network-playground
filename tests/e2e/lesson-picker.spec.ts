import { expect, test, type Page } from '@playwright/test';
import { ready } from './atelier-helpers';

async function openLessons(page: Page, width: number, height = 900) {
    await page.setViewportSize({ width, height });
    await page.goto('./');
    await ready(page);
    await page.getByRole('button', { name: 'Lessons', exact: true }).click();
    await expect(page.getByRole('complementary', { name: 'Guided lesson mode' })).toBeVisible();
}

test('the picker and Start button are visible on a first phone visit', async ({ page }) => {
    await openLessons(page, 390, 844);

    await expect(page.getByRole('combobox', { name: 'Guided lesson' })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Start lesson and reset' })).toBeVisible();
    await expect(page.getByRole('button', { name: /guided lesson drawer/ })).toHaveCount(0);
});

for (const width of [1440, 900, 768, 760, 759, 390]) {
    test(`one keyboard-operable lesson picker at ${width}px`, async ({ page }) => {
        await openLessons(page, width);
        const compact = width < 760;
        const select = page.getByRole('combobox', { name: 'Guided lesson' });
        const item = page.getByRole('button', { name: /Regression Plane Baseline.*Switch from/ });
        await expect(select).toHaveCount(compact ? 1 : 0);
        await expect(item).toHaveCount(compact ? 0 : 1);
        await expect(page.getByRole('heading', { name: 'Single Neuron Linear Separator' })).toBeVisible();

        // Tab from the last control above the library reaches the visible picker.
        await page.getByRole('region', { name: 'Training controls' }).getByText('Ready · choose Play to begin').focus();
        await page.keyboard.press('Tab');
        if (compact) {
            await expect(select).toBeFocused();
            await page.keyboard.press('ArrowDown');
            await expect(select).toHaveValue('lesson-regression-plane-baseline');
        } else {
            await expect(page.locator('.lesson-list button').first()).toBeFocused();
            await page.keyboard.press('Tab');
            await expect(item).toBeFocused();
            await page.keyboard.press('Enter');
            await expect(item).toHaveAttribute('aria-pressed', 'true');
        }
        await expect(page.getByRole('heading', { name: 'Regression Plane Baseline' })).toBeVisible();
        expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(1);
    });
}
