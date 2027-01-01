import { useRef, useState } from 'react';
import { useCanRedo, useCanUndo, useEditHistory } from '../../store/editHistory.ts';
import { Icon } from '../atelier/ui.tsx';

interface ChangeActionsProps {
    changing: boolean;
    onChanging(open: boolean): void;
    onUndo(): void;
    onRedo(): void;
}

export function ChangeActions({ changing, onChanging, onUndo, onRedo }: ChangeActionsProps) {
    const canUndo = useCanUndo();
    const canRedo = useCanRedo();
    const said = useEditHistory((state) => state.said);
    const turn = useEditHistory((state) => state.turn);
    // A focused button stays, even if the history ends under it.
    const [focused, setFocused] = useState(false);
    const pair = useRef<HTMLSpanElement>(null);
    const step = (name: 'undo' | 'redo', label: string, can: boolean, action: () => void) =>
        <button type="button" className="atelier-icon-button" aria-label={label} title={label} aria-disabled={!can} onClick={() => { if (can) action(); }}><Icon name={name} /></button>;
    return <div className="change-actions">
        {(canUndo || canRedo || focused) && <span ref={pair} className="change-history" onFocus={() => setFocused(true)}
            onBlur={(event) => { if (!pair.current?.contains(event.relatedTarget)) setFocused(false); }}>
            {step('undo', 'Undo', canUndo, onUndo)}{step('redo', 'Redo', canRedo, onRedo)}
        </span>}
        <button type="button" aria-expanded={changing} aria-controls="change-panel" title="Change the dots, inputs and layers" onClick={() => onChanging(!changing)}>Change</button>
        {/* The key adds the words anew, so a second undo is announced too. */}
        <span className="sr-only" role="status" aria-label="Undo">{said && <span key={turn}>{said}</span>}</span>
    </div>;
}
