import { expect, test } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { identity, ready, utility } from './atelier-helpers';

test('a same-view import cannot leave a selectable link to the previous recipe', async ({ page }) => {
    await page.goto('./');
    await ready(page);
    // Exercise the real fallback without writing to a system clipboard.
    await page.evaluate(() => Object.defineProperty(navigator, 'clipboard', { value: undefined }));
    await utility(page, 'Export / import');
    const copy = page.getByRole('button', { name: 'Copy setup link' });
    const fallback = page.getByLabel('Selectable setup link');
    const download = async () => {
        const file = page.waitForEvent('download');
        await page.getByRole('button', { name: 'Export JSON setup' }).click();
        return JSON.parse(await readFile(await (await file).path(), 'utf8'));
    };
    const imported = await download();
    imported.recipe.model.seed += 1; // Same view, different model.
    await copy.click();
    await expect(fallback).toHaveValue(/^http/);
    const before = await identity(page);
    await expect(fallback).toHaveValue(before.url);
    await page.getByLabel('Import setup JSON file').setInputFiles({
        name: 'new-seed.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(imported)),
    });
    const review = page.getByRole('region', { name: 'Imported setup review' });
    await expect(review).toBeVisible();
    await expect(fallback).toHaveValue(before.url);
    await review.getByRole('button', { name: 'Apply imported setup' }).click();
    await expect(review).toBeHidden();
    await expect(copy).toBeEnabled();
    await expect.poll(async () => (await identity(page)).generation).not.toBe(before.generation);
    await expect(page).not.toHaveURL(before.url);
    await expect(fallback).toHaveCount(0);
    expect(await download()).toEqual(imported);
    const committed = page.url();
    await copy.click();
    await expect(fallback).toHaveValue(committed);
});
