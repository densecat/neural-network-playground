import { expect, type Page } from '@playwright/test';

export type LabSection = 'Setup' | 'Numbers' | 'Under the hood' | 'Saved' | 'Code';
export type Theme = 'system' | 'light' | 'dark';
const THEMES: Record<Theme, string> = { system: 'System colors', light: 'Light', dark: 'Dark' };

export const transport = (page: Page) => page.getByRole('region', { name: 'Training controls', exact: true });
export const currentRun = (page: Page) => page.locator('section[role="region"][aria-label="Current run"]');
export const labTabs = (page: Page) => page.getByRole('tablist', { name: 'Lab sections' });

export async function ready(page: Page): Promise<void> {
    await expect(page.getByRole('main', { name: 'Neural network playground workspace' })).toBeVisible();
    await expect(transport(page)).toHaveAttribute('data-model-generation', /.+/);
    await expect(page.getByRole('button', { name: 'Run one training step' })).toBeEnabled();
}

export async function play(page: Page): Promise<void> {
    await page.getByRole('button', { name: 'Play', exact: true }).click();
    await expect(page.getByRole('region', { name: 'Network', exact: true })).toBeVisible();
}

export async function lab(page: Page, section: LabSection): Promise<void> {
    const button = page.getByRole('button', { name: 'Lab', exact: true });
    if (await button.getAttribute('aria-expanded') === 'false') await button.click();
    const tab = labTabs(page).getByRole('tab', { name: section, exact: true });
    if (await tab.getAttribute('aria-selected') !== 'true') await tab.click();
    await expect(tab).toHaveAttribute('aria-selected', 'true');
}

export async function learning(page: Page): Promise<void> {
    await lab(page, 'Numbers');
    await expect(currentRun(page)).toBeVisible();
}

export async function expectEvidence(page: Page, step: number): Promise<void> {
    await expect(transport(page)).toHaveAttribute('data-model-step', String(step));
    await expect(currentRun(page)).toContainText(new RegExp(`Full evaluation \\d+ at step ${step.toLocaleString('en-US')}(?![0-9,])`));
}

export async function menu(page: Page, name: 'Lessons' | 'Shortcuts & help'): Promise<void> {
    await page.getByRole('button', { name: 'More', exact: true }).click();
    await page.getByRole('menuitem', { name, exact: true }).click();
}

export async function setTheme(page: Page, theme: Theme): Promise<void> {
    await page.getByRole('button', { name: 'More', exact: true }).click();
    const choice = page.getByRole('menuitemradio', { name: THEMES[theme], exact: true });
    await choice.click();
    await expect(choice).toHaveAttribute('aria-checked', 'true');
    await page.keyboard.press('Escape');
    await expect(page.getByRole('menu')).toHaveCount(0);
}

export async function identity(page: Page) {
    return {
        url: page.url(),
        generation: await transport(page).getAttribute('data-model-generation'),
        revision: await transport(page).getAttribute('data-model-revision'),
        step: await transport(page).getAttribute('data-model-step'),
    };
}

/** Applies the setup form and waits for the new model. */
export async function applySetup(page: Page): Promise<void> {
    await page.getByRole('button', { name: 'Apply changes', exact: true }).click();
    await expect(page.getByRole('region', { name: 'Experiment setup' })).toHaveAttribute('aria-busy', 'false');
    await expect(page.getByRole('button', { name: 'Cancel', exact: true })).toBeDisabled();
    await ready(page);
}

export async function applyDataset(page: Page, name: string): Promise<void> {
    await lab(page, 'Setup');
    await page.locator('.atelier-datasets').getByRole('button', { name, exact: true }).click();
    await applySetup(page);
}

export async function applyPreset(page: Page, title: string): Promise<void> {
    await lab(page, 'Setup');
    const presets = page.locator('.atelier-recipe-presets');
    if (await presets.getAttribute('open') === null) await page.getByText('Start from a preset', { exact: true }).click();
    await page.getByRole('group', { name: 'Recipe presets' }).getByRole('button', { name: new RegExp(`^${title}`) }).click();
    await applySetup(page);
}
