// Undo and redo for edits made directly to the network.
import { create } from 'zustand';
import { canonicalizeJson } from '@nn-playground/shared';
import { commitRecipeEdit } from './commitRecipeEdit.ts';
import { usePlaygroundStore } from './usePlaygroundStore.ts';
import type { RecipeEditResult, ReadonlyExperimentRecipeV2 } from './recipeEdits.ts';

export type RecipeEdit = (recipe: ReadonlyExperimentRecipeV2) => RecipeEditResult;
/** One direct edit of the network. Edits in a row with the same `merge` key are undone together. */
export type EditNetwork = (edit: RecipeEdit, options?: { readonly merge?: string }) => void;

type Recipe = Extract<RecipeEditResult, { ok: true }>['recipe'];
interface Entry { readonly before: Recipe; readonly after: Recipe }

const LIMIT = 50;

interface EditHistory {
    readonly past: readonly Entry[];
    readonly future: readonly Entry[];
    /** The recipe this history leads to, in canonical form. */
    readonly expected: string | null;
    /** The key the next edit can join the last entry with. */
    readonly merge: string | null;
    /** What to tell a screen reader; `turn` changes so that a repeat is said again. */
    readonly said: 'Undone' | 'Redone' | null;
    readonly turn: number;
    editNetwork: EditNetwork;
    undo(): void;
    redo(): void;
    clear(): void;
}

const EMPTY = { past: [], future: [], expected: null, merge: null, said: null } as const;

export const useEditHistory = create<EditHistory>((set, get) => {
    /** The newest recipe, after dropping a history that no longer leads to it. */
    const newest = () => {
        const recipe = usePlaygroundStore.getState().latestRecipe();
        const { expected } = get();
        if (expected !== null && (!recipe || canonicalizeJson(recipe) !== expected)) get().clear();
        return recipe;
    };

    const travel = (from: 'past' | 'future') => {
        if (!newest()) return;
        const entry = get()[from].at(-1);
        if (!entry) return;
        const back = from === 'past';
        const recipe = back ? entry.before : entry.after;
        const to = back ? 'future' : 'past';
        set((state) => ({
            ...state,
            [from]: state[from].slice(0, -1),
            [to]: [...state[to], entry],
            expected: canonicalizeJson(recipe),
            merge: null,
            said: back ? 'Undone' : 'Redone',
            turn: state.turn + 1,
        }));
        void commitRecipeEdit('network', () => ({ ok: true, recipe }));
    };

    return {
        ...EMPTY,
        turn: 0,
        editNetwork: (edit, options) => {
            const base = newest();
            if (!base) return;
            const preview = edit(base);
            // An edit that changes nothing must not restart training.
            if (preview.ok && canonicalizeJson(preview.recipe) === canonicalizeJson(base)) return;
            void commitRecipeEdit('network', (recipe) => {
                const result = edit(recipe);
                if (!result.ok) return result;
                const key = options?.merge ?? null;
                const { past, merge } = get();
                const joined = key !== null && key === merge ? past.at(-1) : undefined;
                const entry = { before: joined?.before ?? recipe as Recipe, after: result.recipe };
                const after = canonicalizeJson(entry.after);
                const undone = canonicalizeJson(entry.before) === after;
                const kept = joined ? past.slice(0, -1) : past;
                set({
                    past: undone ? kept : [...kept, entry].slice(-LIMIT),
                    future: [],
                    expected: after,
                    merge: undone ? null : key,
                    said: null,
                });
                return result;
            });
        },
        undo: () => travel('past'),
        redo: () => travel('future'),
        clear: () => set(EMPTY),
    };
});

// Anything else that changes the experiment, including a rollback, ends the history.
usePlaygroundStore.subscribe(({ access, preparation }) => {
    const { expected, clear } = useEditHistory.getState();
    if (expected === null || preparation.status === 'preparing') return;
    if (access.status !== 'ready' || canonicalizeJson(access.prepared.document.recipe) !== expected) clear();
});

export const useCanUndo = () => useEditHistory((state) => state.past.length > 0);
export const useCanRedo = () => useEditHistory((state) => state.future.length > 0);
