import { expect, test } from '@playwright/test';
import { lab, menu, play, ready, setTheme } from './atelier-helpers';

for (const width of [1440, 1280, 390]) {
    test(`active lesson aligns with the workspace at ${width}px in both themes`, async ({ page }) => {
        await page.setViewportSize({ width, height: 1024 });
        await page.goto('./');
        await ready(page);
        await menu(page, 'Lessons');
        if (width < 900) {
            await page.getByRole('combobox', { name: 'Guided lesson', exact: true }).selectOption({ label: 'Circle With One Hidden Layer' });
        } else await page.locator('.lesson-list').getByRole('button', { name: /Circle With One Hidden Layer/ }).click();
        await page.getByRole('button', { name: 'Start lesson and reset', exact: true }).click();
        await ready(page);
        for (const theme of ['light', 'dark'] as const) {
            await setTheme(page, theme);
            for (const screen of ['Lab', 'Play'] as const) {
                if (screen === 'Lab') await lab(page, 'Setup');
                else await play(page);
                const guide = page.getByRole('complementary', { name: 'Guided lesson mode' });
                await expect(guide).toBeVisible();
                const [lessonBox, workspaceBox] = await Promise.all([
                    guide.boundingBox(), page.locator('.atelier-workspace').boundingBox(),
                ]);
                expect(lessonBox).not.toBeNull();
                expect(workspaceBox).not.toBeNull();
                if (width >= 1200) {
                    expect(Math.abs(lessonBox!.y - workspaceBox!.y)).toBeLessThanOrEqual(1);
                    expect(lessonBox!.x).toBeGreaterThan(workspaceBox!.x + workspaceBox!.width);
                } else if (width > 900) expect(lessonBox!.y).toBeGreaterThanOrEqual(workspaceBox!.y + workspaceBox!.height);
                else expect(lessonBox!.y + lessonBox!.height).toBeLessThanOrEqual(workspaceBox!.y);
                expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(1);
            }
        }
    });
}
