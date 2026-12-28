import { useLayoutStore } from '../store/useLayoutStore.ts';
import type { RelatedPanelId } from './trainingExplanations.ts';

interface FocusOptions {
    root?: ParentNode;
    scheduleFocus?: (focus: () => void) => void;
}

export function focusExplanationActionTarget(panelId: RelatedPanelId, { root = document, scheduleFocus = requestAnimationFrame }: FocusOptions = {}) {
    const state = useLayoutStore.getState();
    let selector: string;
    if (panelId === 'config' || panelId === 'code') { state.openLab('code'); selector = '#lab-tab-code'; }
    else if (panelId === 'history') { state.openLab('saved'); selector = '#lab-tab-saved'; }
    else if (panelId === 'inspection') { state.openLab('hood'); selector = '#lab-tab-hood'; }
    else if (panelId === 'boundary' || panelId === 'loss' || panelId === 'confusion') { state.openLab('numbers'); selector = `#lab-${panelId}`; }
    else {
        const part = panelId === 'hyperparams' ? 'training' : panelId === 'network' || panelId === 'features' ? 'network' : 'dataset';
        state.openSetup(part);
        selector = `#setup-${part}`;
    }
    scheduleFocus(() => root.querySelector<HTMLElement>(selector)?.focus());
}
