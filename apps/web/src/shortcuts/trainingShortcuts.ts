export type TrainingShortcutAction = 'play-pause' | 'step' | 'reset';

export const TRAINING_SHORTCUTS = [
    { code: 'Space', label: 'Space', description: 'Play or pause training', action: 'play-pause' },
    { code: 'ArrowRight', label: '→', description: 'Step training once', action: 'step' },
    { code: 'KeyR', label: 'R', description: 'Reset training', action: 'reset' },
] as const satisfies readonly {
    code: string;
    label: string;
    description: string;
    action: TrainingShortcutAction;
}[];

const SHORTCUT_BLOCKED_ROLES = new Set(['button', 'tab', 'switch', 'slider']);

function isEditableShortcutTarget(target: EventTarget | null) {
    if (!(target instanceof Element)) return false;
    if (target === document.body || target === document.documentElement) return false;

    let element: Element | null = target;
    while (element) {
        if (
            element instanceof HTMLButtonElement ||
            element instanceof HTMLInputElement ||
            element instanceof HTMLSelectElement ||
            element instanceof HTMLTextAreaElement ||
            element instanceof HTMLAnchorElement
        ) {
            return true;
        }

        const role = element.getAttribute('role');
        if (role && SHORTCUT_BLOCKED_ROLES.has(role)) return true;

        const tabIndex = element.getAttribute('tabindex');
        if (tabIndex !== null && tabIndex !== '-1') return true;
        if (element instanceof HTMLElement && element.tabIndex >= 0) return true;

        const contentEditable = element.getAttribute('contenteditable');
        if (contentEditable !== null && contentEditable.toLowerCase() !== 'false') return true;

        element = element.parentElement;
    }

    return false;
}

export function resolveTrainingShortcut(event: KeyboardEvent): TrainingShortcutAction | null {
    if (event.repeat || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return null;
    if (isEditableShortcutTarget(event.target)) return null;
    return TRAINING_SHORTCUTS.find(({ code }) => code === event.code)?.action ?? null;
}

export const HISTORY_SHORTCUTS = [
    { label: 'Ctrl/⌘ Z', description: 'Undo a network change' },
    { label: 'Ctrl/⌘ Shift Z', description: 'Redo (also Ctrl Y)' },
] as const;

// Unlike the training keys, these still work from buttons, sliders and checkboxes.
const TEXT_ENTRY = 'textarea, select, [contenteditable]:not([contenteditable="false"]), '
    + 'input:not([type="range"]):not([type="checkbox"]):not([type="radio"]):not([type="button"])';

export function resolveHistoryShortcut(event: KeyboardEvent): 'undo' | 'redo' | null {
    if (event.repeat || event.altKey || !(event.ctrlKey || event.metaKey)) return null;
    if (event.target instanceof Element && event.target.closest(TEXT_ENTRY)) return null;
    const key = event.key.toLowerCase();
    if (key === 'z') return event.shiftKey ? 'redo' : 'undo';
    return key === 'y' && event.ctrlKey && !event.shiftKey ? 'redo' : null;
}
