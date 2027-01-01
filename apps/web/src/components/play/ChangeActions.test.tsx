import { beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { DEFAULT_EXPERIMENT_DOCUMENT } from '@nn-playground/shared';
import { useEditHistory } from '../../store/editHistory.ts';
import { reshuffleDataSeed } from '../../store/recipeEdits.ts';
import { usePlaygroundStore } from '../../store/usePlaygroundStore.ts';
import { ChangeActions } from './ChangeActions.tsx';

const settled = () => act(() => vi.waitFor(() => {
    expect(usePlaygroundStore.getState().preparation.status).not.toBe('preparing');
}));

describe('ChangeActions', () => {
    const props = { changing: false, onChanging: vi.fn(), onUndo: () => useEditHistory.getState().undo(), onRedo: () => useEditHistory.getState().redo() };
    beforeEach(async () => {
        await usePlaygroundStore.getState().replaceDocument(DEFAULT_EXPERIMENT_DOCUMENT);
        useEditHistory.getState().clear();
    });

    it('toggles the change panel', () => {
        render(<ChangeActions {...props} />);
        const change = screen.getByRole('button', { name: 'Change' });
        expect(change).toHaveAttribute('aria-expanded', 'false');
        expect(change).toHaveAttribute('aria-controls', 'change-panel');
        fireEvent.click(change);
        expect(props.onChanging).toHaveBeenCalledWith(true);
    });

    it('shows undo and redo only once there is something to step through, and says the result', async () => {
        render(<ChangeActions {...props} />);
        expect(screen.queryByRole('button', { name: 'Undo' })).toBeNull();

        act(() => useEditHistory.getState().editNetwork(reshuffleDataSeed));
        await settled();
        const undo = screen.getByRole('button', { name: 'Undo' });
        const redo = screen.getByRole('button', { name: 'Redo' });
        expect(redo).toHaveAttribute('aria-disabled', 'true');

        act(() => undo.focus());
        fireEvent.click(undo);
        await settled();
        expect(screen.getByRole('status', { name: 'Undo' })).toHaveTextContent('Undone');
        expect(undo).toHaveAttribute('aria-disabled', 'true');
        expect(undo).toHaveFocus();

        act(() => useEditHistory.getState().clear());
        expect(undo).toHaveFocus();
        act(() => undo.blur());
        expect(screen.queryByRole('button', { name: 'Undo' })).toBeNull();
    });
});
