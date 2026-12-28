import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { LAB_SECTIONS } from '../productShell/atelierTypes.ts';
import { createLayoutStore, LAYOUT_STORAGE_KEY, LEGACY_LAYOUT_STORAGE_KEY } from './useLayoutStore.ts';

const store20 = (state: Record<string, unknown>) => localStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify({ state, version: 0 }));

describe('local layout preferences', () => {
    beforeEach(() => window.localStorage.clear());
    afterEach(() => vi.restoreAllMocks());
    it('starts new visitors on Play with the Lab closed and no retired state', () => {
        const state = createLayoutStore().getState();
        expect(state).toMatchObject({ destination: 'playground', lab: null, graphView: 'weights', edgeFilter: 'all' });
        for (const key of ['view', 'phase', 'activeTabLeft', 'activeTabRight', 'workspaceTab', 'resultsTab', 'audienceMode', 'exportRequest']) expect(state).not.toHaveProperty(key);
    });
    it.each(['dataset', 'network', 'training'] as const)('opens %s setup atomically without affecting the lesson session', (tab) => {
        const store = createLayoutStore();
        store.getState().setActiveLessonStep('lesson-xor-hidden-layers', 1);
        store.getState().navigate('lessons');
        const request = store.getState().setupRequest;
        let transitions = 0;
        const unsubscribe = store.subscribe(() => { transitions++; });
        store.getState().openSetup(tab); unsubscribe();
        expect(transitions).toBe(1);
        expect(store.getState()).toMatchObject({ destination: 'playground', lab: 'setup', setupTab: tab, setupRequest: request + 1, activeLessonId: 'lesson-xor-hidden-layers', activeLessonStepIndex: 1 });
    });
    it.each(LAB_SECTIONS)('opens the %s section from Lessons, and closing returns to Play', (section) => {
        const store = createLayoutStore();
        store.getState().navigate('lessons');
        store.getState().openLab(section);
        expect(store.getState()).toMatchObject({ destination: 'playground', lab: section });
        store.getState().closeLab();
        expect(store.getState()).toMatchObject({ destination: 'playground', lab: null });
    });
    it('persists navigation and code choice outside the experiment URL but excludes transient state', () => {
        const store = createLayoutStore();
        const hash = location.hash;
        store.getState().openSetup('training');
        store.getState().openLab('code');
        store.getState().setInspectTab('gradients'); store.getState().setCodeExportTab('numpy');
        store.getState().setGraphView('activations'); store.getState().setEdgeFilter('strong');
        store.getState().setActiveLessonStep('lesson-xor-hidden-layers', 2);
        expect(location.hash).toBe(hash);
        const stored = JSON.parse(localStorage.getItem(LAYOUT_STORAGE_KEY)!);
        expect(stored.state).toEqual({ destination: 'playground', lab: 'code', setupTab: 'training', inspectTab: 'gradients', codeExportTab: 'numpy' });
        expect(createLayoutStore().getState()).toMatchObject({ ...stored.state, graphView: 'weights', edgeFilter: 'all', activeLessonId: null, activeLessonStepIndex: null });
    });
    it('exits a lesson without leaving the workspace', () => {
        const store = createLayoutStore();
        store.getState().openLab('numbers');
        store.getState().setActiveLessonStep('lesson-circle-hidden-layer', 1);
        store.getState().clearActiveLessonStep();
        expect(store.getState()).toMatchObject({ activeLessonId: null, activeLessonStepIndex: null, lab: 'numbers' });
    });
    it('keeps navigation usable when storage writes fail', () => {
        const store = createLayoutStore();
        vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new Error('quota'); });
        expect(() => store.getState().openLab('hood')).not.toThrow();
        expect(store.getState().lab).toBe('hood');
    });

    const tabbedCases: Array<[Record<string, unknown>, Record<string, unknown>]> = [
        [{ destination: 'playground', workspaceTab: 'network' }, { destination: 'playground', lab: null }],
        [{ workspaceTab: 'setup', setupTab: 'training' }, { lab: 'setup', setupTab: 'training' }],
        [{ workspaceTab: 'results', resultsTab: 'boundary' }, { lab: null }],
        [{ workspaceTab: 'results', resultsTab: 'learning' }, { lab: 'numbers' }],
        [{ workspaceTab: 'results', resultsTab: 'errors' }, { lab: 'numbers' }],
        [{ workspaceTab: 'inspect', inspectTab: 'gradients' }, { lab: 'hood', inspectTab: 'gradients' }],
        [{ destination: 'saved-runs', workspaceTab: 'network' }, { destination: 'playground', lab: 'saved' }],
        [{ destination: 'lessons', workspaceTab: 'network', audienceMode: 'lab' }, { destination: 'lessons', lab: null }],
    ];
    it.each(tabbedCases)('opens settings stored by 2.0 at their new place: %j', (state, expected) => {
        store20(state);
        expect(createLayoutStore().getState()).toMatchObject(expected);
    });

    const legacyCases: Array<[Record<string, unknown>, Record<string, unknown>]> = [
        [{ view: 'build', activeRecipeSection: 'presets' }, { lab: 'setup', setupTab: 'dataset' }],
        [{ view: 'build', activeRecipeSection: 'features' }, { lab: 'setup', setupTab: 'network' }],
        [{ view: 'build', activeRecipeSection: 'hyperparams', activeEvidenceView: 'boundary', audienceMode: 'lab', buildContextOpen: true }, { lab: 'setup', setupTab: 'training' }],
        [{ phase: 'run', activeTabLeft: 'network', activeTabRight: 'confusion', layout: 'split', codeExportTab: 'tfjs' }, { lab: 'numbers', setupTab: 'network', codeExportTab: 'tfjs' }],
        [{ view: 'run', activeEvidenceView: 'inspection', audienceMode: 'beginner' }, { lab: 'hood' }],
        [{ view: 'run', activeEvidenceView: 'history' }, { destination: 'playground', lab: 'saved' }],
        [{ view: 'run', activeEvidenceView: 'boundary' }, { lab: null }],
        [{ view: 'run', activeEvidenceView: 'loss' }, { lab: 'numbers' }],
        [{ view: 'run', activeRecipeSection: 'features', activeEvidenceView: 'code', codeExportTab: 'numpy' }, { lab: 'code', setupTab: 'network', codeExportTab: 'numpy' }],
        [{ view: 'build', activeRecipeSection: 'config', activeEvidenceView: 'code' }, { lab: 'code' }],
        [{ view: 'run', activeRecipeSection: 'config', activeEvidenceView: 'loss' }, { lab: 'numbers' }],
        [{ phase: 'build', activeTabLeft: 'config', activeTabRight: 'code' }, { lab: 'code' }],
        [{ phase: 'run', activeTabLeft: 'config', activeTabRight: 'code' }, { lab: 'code' }],
    ];
    it.each(legacyCases)('migrates selections from before 2.0 %j without writing or deleting the old key', (state, expected) => {
        const serialized = JSON.stringify({ state, version: 0 }); localStorage.setItem(LEGACY_LAYOUT_STORAGE_KEY, serialized);
        const store = createLayoutStore(); expect(store.getState()).toMatchObject(expected);
        store.getState().navigate('lessons'); expect(localStorage.getItem(LEGACY_LAYOUT_STORAGE_KEY)).toBe(serialized);
        expect(localStorage.getItem(LAYOUT_STORAGE_KEY)).not.toBeNull();
    });
    it('prefers the current choice over every stale alias, including a closed Lab', () => {
        store20({ destination: 'playground', lab: null, workspaceTab: 'inspect', view: 'run', activeEvidenceView: 'code' });
        expect(createLayoutStore().getState().lab).toBeNull();
        store20({ workspaceTab: 'inspect', view: 'run', activeEvidenceView: 'code' });
        expect(createLayoutStore().getState().lab).toBe('hood');
    });
    it('sanitizes invalid values while ignoring persisted active lessons', () => {
        store20({ destination: 'nowhere', lab: 'missing', view: 'debug', phase: 'debug', setupTab: 'missing', inspectTab: 'missing', codeExportTab: 'missing', activeLessonId: 'stale', activeLessonStepIndex: 4 });
        expect(createLayoutStore().getState()).toMatchObject({ destination: 'playground', lab: null, setupTab: 'dataset', inspectTab: 'trace', codeExportTab: 'pseudocode', activeLessonId: null, activeLessonStepIndex: null });
    });
    it('ignores malformed legacy JSON and keeps fresh defaults', () => {
        localStorage.setItem(LEGACY_LAYOUT_STORAGE_KEY, '{broken'); expect(createLayoutStore().getState().lab).toBeNull();
    });
});
