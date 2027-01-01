import { act, fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { usePlaygroundStore } from '../../store/usePlaygroundStore.ts';
import { DEFAULT_EXPERIMENT_DOCUMENT } from '@nn-playground/shared';
import { currentPreparedForTest, installPreparedForTest } from '../../test/playgroundStoreTestUtils.ts';
import type { RecipeEdit } from '../../store/editHistory.ts';
import type { ReadonlyExperimentRecipeV2 } from '../../store/recipeEdits.ts';
import { ChangePanel } from './ChangePanel.tsx';

const current = (): ReadonlyExperimentRecipeV2 => currentPreparedForTest()!.document.recipe;
/** Puts a changed recipe in the store, as a publication would. */
function publish(change: (recipe: ReadonlyExperimentRecipeV2) => object) {
    const prepared = currentPreparedForTest()!;
    const recipe = { ...prepared.document.recipe, ...change(current()) };
    act(() => installPreparedForTest({ ...prepared, document: { ...prepared.document, recipe } } as typeof prepared));
}
const onEdit = vi.fn<(edit: RecipeEdit, options?: { merge?: string }) => void>();
const onClose = vi.fn();
const edited = () => {
    const result = onEdit.mock.lastCall![0](current());
    if (!result.ok) throw new Error(result.issue.kind);
    return result.recipe;
};
const button = (name: string) => screen.getByRole('button', { name });

describe('ChangePanel', () => {
    beforeEach(async () => {
        await usePlaygroundStore.getState().replaceDocument(DEFAULT_EXPERIMENT_DOCUMENT);
        vi.clearAllMocks();
    });
    const show = () => render(<ChangePanel onEdit={onEdit} onClose={onClose} />);

    it('picks another dataset and marks the current one', () => {
        publish((r) => ({ task: { ...r.task, dataset: 'circle' } }));
        show();
        expect(button('Circle')).toHaveAttribute('aria-pressed', 'true');
        fireEvent.click(button('Circle'));
        expect(onEdit).not.toHaveBeenCalled();
        fireEvent.click(button('Spiral'));
        expect(edited().task.dataset).toBe('spiral');
    });

    it('switches inputs, but keeps the last one on', () => {
        publish(() => ({ inputs: { featureIds: ['x'] } }));
        show();
        const last = button('Input X₁');
        expect(last).toHaveAttribute('aria-disabled', 'true');
        expect(last).toHaveAttribute('title', 'The network needs at least one input');
        fireEvent.click(last);
        expect(onEdit).not.toHaveBeenCalled();
        fireEvent.click(button('Input X₁²'));
        expect(edited().inputs.featureIds).toEqual(['x', 'xSquared']);
    });

    it('adds and removes hidden layers between 0 and 6', () => {
        publish((r) => ({ model: { ...r.model, hiddenLayers: [3] } }));
        show();
        expect(screen.getByRole('status')).toHaveTextContent('1 hidden layer');
        fireEvent.click(button('Add a hidden layer'));
        expect(edited().model.hiddenLayers).toEqual([3, 4]);
        fireEvent.click(button('Remove the last hidden layer'));
        expect(edited().model.hiddenLayers).toEqual([]);
        onEdit.mockClear();

        publish((r) => ({ model: { ...r.model, hiddenLayers: [] } }));
        expect(button('Remove the last hidden layer')).toHaveAttribute('aria-disabled', 'true');
        expect(button('Remove the last hidden layer')).not.toBeDisabled();
        fireEvent.click(button('Remove the last hidden layer'));
        publish((r) => ({ model: { ...r.model, hiddenLayers: [1, 1, 1, 1, 1, 1] } }));
        expect(screen.getByRole('status')).toHaveTextContent('6 hidden layers');
        fireEvent.click(button('Add a hidden layer'));
        expect(onEdit).not.toHaveBeenCalled();
    });

    it('commits the messiness on the native change event only', () => {
        publish((r) => ({ data: { ...r.data, noise: 10 } }));
        show();
        const slider = screen.getByRole('slider', { name: 'Messiness' }) as HTMLInputElement;
        fireEvent.input(slider, { target: { value: '25' } });
        expect(slider).toHaveAttribute('aria-valuetext', '25%');
        expect(onEdit).not.toHaveBeenCalled();
        act(() => { slider.dispatchEvent(new Event('change', { bubbles: true })); });
        expect(onEdit).toHaveBeenCalledTimes(1);
        expect(onEdit.mock.lastCall![1]).toEqual({ merge: 'noise' });
        expect(edited().data.noise).toBe(25);
        // Undo or another dataset publishes a recipe of its own.
        publish((r) => ({ data: { ...r.data, noise: 70 } }));
        expect(slider.value).toBe('70');
        expect(slider.max).toBe('70');
    });

    it('closes with Escape and returns focus to what opened it', () => {
        render(<><button type="button" aria-controls="change-panel">Change</button><ChangePanel onEdit={onEdit} onClose={onClose} /></>);
        expect(document.body).toHaveFocus();
        button('Spiral').focus();
        fireEvent.keyDown(button('Spiral'), { key: 'Escape' });
        expect(onClose).toHaveBeenCalledTimes(1);
        expect(button('Change')).toHaveFocus();
    });
});
