import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { LayerSizeControls } from './LayerSizeControls.tsx';

const setup = (widths: number[]) => {
    const onStep = vi.fn();
    const onReveal = vi.fn();
    const view = (next: number[]) => <LayerSizeControls fit="label" onStep={onStep} onReveal={onReveal}
        layers={next.map((width, index) => ({ width, x: index * 100 }))} />;
    const { rerender } = render(view(widths));
    return { onStep, onReveal, update: (next: number[]) => rerender(view(next)) };
};
const add = (layer: number) => screen.getByRole('button', { name: `Add a neuron to hidden layer ${layer}` });
const remove = (layer: number) => screen.getByRole('button', { name: `Remove a neuron from hidden layer ${layer}` });

describe('LayerSizeControls', () => {
    it('names each layer with its size and asks for one neuron more or less', () => {
        const { onStep } = setup([4, 1]);
        expect(screen.getByRole('group', { name: 'Hidden layer 1: 4 neurons' })).toBeInTheDocument();
        expect(screen.getByRole('group', { name: 'Hidden layer 2: 1 neuron' })).toBeInTheDocument();
        fireEvent.click(add(2));
        fireEvent.click(remove(1));
        expect(onStep.mock.calls).toEqual([[1, 1], [0, -1]]);
    });

    it('stops at 1 and 16 neurons but keeps the button focusable', () => {
        const { onStep } = setup([16, 1]);
        for (const button of [add(1), remove(2)]) {
            expect(button).toHaveAttribute('aria-disabled', 'true');
            button.focus();
            expect(button).toHaveFocus();
            fireEvent.click(button);
        }
        expect(onStep).not.toHaveBeenCalled();
        expect(remove(1)).not.toHaveAttribute('aria-disabled');
        expect(add(2)).not.toHaveAttribute('aria-disabled');
    });

    it('tells a screen reader the new size, and says nothing before an edit', () => {
        const { update } = setup([4]);
        const status = screen.getByRole('status', { name: 'Layer size' });
        expect(status).toBeEmptyDOMElement();
        fireEvent.click(add(1));
        update([5]);
        expect(status).toHaveTextContent('Hidden layer 1 has 5 neurons');
    });

    it('asks the graph to show a layer that takes focus', () => {
        const { onReveal } = setup([4, 4]);
        fireEvent.focus(add(2));
        expect(onReveal).toHaveBeenCalledWith(1);
    });
});
