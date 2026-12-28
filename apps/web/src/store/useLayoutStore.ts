// Local navigation and guidance never enter the shareable experiment document.
import { useStore } from 'zustand';
import { createJSONStorage, persist } from 'zustand/middleware';
import { createStore } from 'zustand/vanilla';
import { LAB_SECTIONS, type Destination, type InspectTab, type LabSection, type SetupTab } from '../productShell/atelierTypes.ts';
import type { EdgeFilter, GraphViewMode } from '../components/visualization/networkGraphPainter.ts';
import { CODE_EXPORT_TABS, EVIDENCE_VIEW_IDS, RECIPE_SECTION_IDS, type CodeExportTab } from '../productShell/shellTypes.ts';

export type { CodeExportTab, EvidenceViewId, RecipeSectionId, LeftTabId, RightTabId, PhaseMode } from '../productShell/shellTypes.ts';
export const LAYOUT_STORAGE_KEY = 'nn-playground-layout-v2';
export const LEGACY_LAYOUT_STORAGE_KEY = 'nn-playground-layout';

const DEFAULT_LAYOUT_STATE = {
    destination: 'playground' as Destination,
    /** The open Lab section, or null while the Lab is closed. */
    lab: null as LabSection | null,
    setupTab: 'dataset' as SetupTab,
    /** Changes on every request to show a Setup part, so repeating one scrolls to it again. */
    setupRequest: 0,
    inspectTab: 'trace' as InspectTab,
    codeExportTab: 'pseudocode' as CodeExportTab,
    graphView: 'weights' as GraphViewMode,
    edgeFilter: 'all' as EdgeFilter,
    activeLessonId: null as string | null,
    activeLessonStepIndex: null as number | null,
};

export interface LayoutStore extends Readonly<typeof DEFAULT_LAYOUT_STATE> {
    navigate(destination: Destination): void;
    openLab(section: LabSection): void;
    closeLab(): void;
    openSetup(tab: SetupTab): void;
    setInspectTab(tab: InspectTab): void;
    setGraphView(view: GraphViewMode): void;
    setEdgeFilter(filter: EdgeFilter): void;
    setCodeExportTab(tab: CodeExportTab): void;
    setActiveLessonStep(lessonId: string, stepIndex: number): void;
    clearActiveLessonStep(): void;
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === 'object' && value !== null;
}
function isOneOf<T extends string>(value: unknown, options: readonly T[]): value is T {
    return typeof value === 'string' && options.includes(value as T);
}

/** Section for navigation stored by the tabbed 2.0 shell. The Network and Prediction tabs became Play. */
const TAB_SECTIONS: Record<string, LabSection | null> = { setup: 'setup', network: null, inspect: 'hood' };

/** Section for navigation stored before 2.0. */
const EVIDENCE_SECTIONS: Record<string, LabSection | null> = {
    boundary: null, loss: 'numbers', confusion: 'numbers', inspection: 'hood', code: 'code', history: 'saved',
};

function storedSection(state: Record<string, unknown>, recipe: string, evidence: string): LabSection | null {
    if ('lab' in state) return isOneOf(state.lab, LAB_SECTIONS) ? state.lab : null;
    if (state.destination === 'saved-runs') return 'saved';
    if (state.workspaceTab === 'results') return isOneOf(state.resultsTab, ['learning', 'errors']) ? 'numbers' : null;
    if (isOneOf(state.workspaceTab, Object.keys(TAB_SECTIONS))) return TAB_SECTIONS[state.workspaceTab];
    const view = isOneOf(state.view, ['build', 'run']) ? state.view : state.phase;
    if (view === 'build') return recipe === 'config' ? 'code' : 'setup';
    return view === 'run' ? EVIDENCE_SECTIONS[evidence] : null;
}

/** Old field names are read only here, never maintained as duplicate live state. */
function sanitizePersistedLayoutState(value: unknown): typeof DEFAULT_LAYOUT_STATE {
    const state = isRecord(value) && isRecord(value.state) ? value.state : value;
    if (!isRecord(state)) return { ...DEFAULT_LAYOUT_STATE };
    const recipe = isOneOf(state.activeRecipeSection, RECIPE_SECTION_IDS) ? state.activeRecipeSection
        : isOneOf(state.activeTabLeft, RECIPE_SECTION_IDS) ? state.activeTabLeft : 'data';
    const evidence = isOneOf(state.activeEvidenceView, EVIDENCE_VIEW_IDS) ? state.activeEvidenceView
        : isOneOf(state.activeTabRight, EVIDENCE_VIEW_IDS) ? state.activeTabRight : 'boundary';
    return {
        ...DEFAULT_LAYOUT_STATE,
        destination: state.destination === 'lessons' ? 'lessons' : 'playground',
        lab: storedSection(state, recipe, evidence),
        setupTab: isOneOf(state.setupTab, ['dataset', 'network', 'training']) ? state.setupTab : recipe === 'hyperparams' ? 'training' : recipe === 'network' || recipe === 'features' ? 'network' : 'dataset',
        inspectTab: isOneOf(state.inspectTab, ['trace', 'activations', 'gradients']) ? state.inspectTab : 'trace',
        codeExportTab: isOneOf(state.codeExportTab, CODE_EXPORT_TABS) ? state.codeExportTab : 'pseudocode',
    };
}

export function createLayoutStore() {
    let initial = DEFAULT_LAYOUT_STATE;
    try {
        if (typeof window !== 'undefined' && !window.localStorage.getItem(LAYOUT_STORAGE_KEY)) {
            const legacy = window.localStorage.getItem(LEGACY_LAYOUT_STORAGE_KEY);
            if (legacy) initial = sanitizePersistedLayoutState(JSON.parse(legacy));
        }
    } catch { /* Unavailable preferences cannot prevent an experiment from opening. */ }
    return createStore<LayoutStore>()(persist((set) => ({
        ...initial,
        navigate: (destination) => set({ destination }),
        openLab: (lab) => set({ destination: 'playground', lab, ...(lab === 'setup' ? { setupTab: 'dataset' as const } : {}) }),
        closeLab: () => set({ destination: 'playground', lab: null }),
        openSetup: (setupTab) => set((state) => ({ destination: 'playground', lab: 'setup', setupTab, setupRequest: state.setupRequest + 1 })),
        setInspectTab: (inspectTab) => set({ inspectTab }),
        setGraphView: (graphView) => set({ graphView }),
        setEdgeFilter: (edgeFilter) => set({ edgeFilter }),
        setCodeExportTab: (codeExportTab) => set({ codeExportTab }),
        setActiveLessonStep: (activeLessonId, activeLessonStepIndex) => set({ activeLessonId, activeLessonStepIndex }),
        clearActiveLessonStep: () => set({ activeLessonId: null, activeLessonStepIndex: null }),
    }), {
        name: LAYOUT_STORAGE_KEY,
        storage: createJSONStorage(() => ({
            getItem: (name) => { try { return window.localStorage.getItem(name); } catch { return null; } },
            setItem: (name, value) => { try { window.localStorage.setItem(name, value); } catch { /* Retain this session's choice. */ } },
            removeItem: (name) => { try { window.localStorage.removeItem(name); } catch { /* Retain this session's choice. */ } },
        })),
        partialize: (state) => ({
            destination: state.destination, lab: state.lab, setupTab: state.setupTab, inspectTab: state.inspectTab,
            codeExportTab: state.codeExportTab,
        }),
        version: 0,
        merge: (persistedState, currentState) => ({ ...currentState, ...(persistedState == null ? {} : sanitizePersistedLayoutState(persistedState)) }),
    }));
}

const layoutStore = createLayoutStore();
type LayoutStoreHook = {
    (): LayoutStore;
    <T>(selector: (state: LayoutStore) => T): T;
} & typeof layoutStore;
const boundUseLayoutStore = ((selector?: (state: LayoutStore) => unknown) => (
    selector ? useStore(layoutStore, selector) : useStore(layoutStore)
)) as LayoutStoreHook;
export const useLayoutStore = Object.assign(boundUseLayoutStore, layoutStore);
