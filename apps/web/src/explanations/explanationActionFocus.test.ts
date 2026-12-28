import { beforeEach, describe, expect, it } from 'vitest';
import { useLayoutStore } from '../store/useLayoutStore.ts';
import { focusExplanationActionTarget } from './explanationActionFocus.ts';

describe('explanation navigation and focus', () => {
    beforeEach(() => {
        localStorage.clear(); document.body.innerHTML = '';
        useLayoutStore.setState({ destination: 'lessons', lab: null, setupTab: 'dataset' });
    });
    it.each([['presets', 'dataset'], ['data', 'dataset'], ['features', 'network'], ['network', 'network'], ['hyperparams', 'training']] as const)('opens %s in the %s part of Setup and focuses its heading', (target, part) => {
        document.body.innerHTML = `<h2 id="setup-${part}" tabindex="-1">Part</h2>`;
        focusExplanationActionTarget(target, { scheduleFocus: (focus) => focus() });
        expect(useLayoutStore.getState()).toMatchObject({ destination: 'playground', lab: 'setup', setupTab: part });
        expect(document.activeElement).toBe(document.querySelector('h2'));
    });
    it.each(['loss', 'confusion', 'boundary'] as const)('opens %s in Numbers and focuses its heading', (target) => {
        document.body.innerHTML = `<h2 id="lab-${target}" tabindex="-1">Evidence</h2>`;
        focusExplanationActionTarget(target, { scheduleFocus: (focus) => focus() });
        expect(useLayoutStore.getState()).toMatchObject({ destination: 'playground', lab: 'numbers' });
        expect(document.activeElement).toBe(document.querySelector('h2'));
    });
    it.each([['inspection', 'hood'], ['config', 'code'], ['code', 'code'], ['history', 'saved']] as const)('opens %s in the %s section and focuses its tab', (target, section) => {
        document.body.innerHTML = `<button id="lab-tab-${section}">Section</button>`;
        focusExplanationActionTarget(target, { scheduleFocus: (focus) => focus() });
        expect(useLayoutStore.getState()).toMatchObject({ destination: 'playground', lab: section });
        expect(document.activeElement).toBe(document.querySelector('button'));
    });
});
