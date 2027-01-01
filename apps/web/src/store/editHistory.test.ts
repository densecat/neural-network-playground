import { beforeEach, describe, expect, it, vi } from 'vitest';
import { DEFAULT_EXPERIMENT_DOCUMENT } from '@nn-playground/shared';
import { useEditHistory, type RecipeEdit } from './editHistory.ts';
import {
    reshuffleDataSeed,
    setHiddenLayers,
    setNoise,
    stepHiddenLayerCount,
    stepHiddenLayerWidth,
    toggleFeature,
} from './recipeEdits.ts';
import { usePlaygroundStore } from './usePlaygroundStore.ts';
import { useTrainingStore } from './useTrainingStore.ts';
import { currentPreparedForTest } from '../test/playgroundStoreTestUtils.ts';

const history = () => useEditHistory.getState();
const recipe = () => currentPreparedForTest()!.document.recipe;
const settled = () => vi.waitFor(() => {
    expect(usePlaygroundStore.getState().preparation.status).not.toBe('preparing');
});
const edit = async (change: RecipeEdit, merge?: string) => {
    history().editNetwork(change, { merge });
    await settled();
};
const wider: RecipeEdit = (r) => stepHiddenLayerWidth(r, 0, 1);
const narrower: RecipeEdit = (r) => stepHiddenLayerWidth(r, 0, -1);

describe('editHistory', () => {
    beforeEach(async () => {
        await usePlaygroundStore.getState().replaceDocument(DEFAULT_EXPERIMENT_DOCUMENT);
        history().clear();
        useTrainingStore.setState({ pendingConfigSource: null, configError: null, configErrorSource: null });
    });

    it('restores the exact recipe, seeds included', async () => {
        const start = recipe();
        await edit(reshuffleDataSeed);
        const changed = recipe();
        expect(changed.data.seed).toBe(start.data.seed + 1);

        history().undo();
        await settled();
        expect(recipe()).toEqual(start);
        expect(useTrainingStore.getState().pendingConfigSource).toBe('network');
        history().redo();
        await settled();
        expect(recipe()).toEqual(changed);
    });

    it('survives fast series of edits and undos', async () => {
        const start = recipe();
        for (let i = 0; i < 20; i++) history().editNetwork(reshuffleDataSeed);
        await settled();
        const end = recipe();
        expect(end.data.seed).toBe(start.data.seed + 20);
        expect(history().past).toHaveLength(20);

        for (let i = 0; i < 20; i++) history().undo();
        await settled();
        expect(recipe()).toEqual(start);
        expect(history().past).toHaveLength(0);
        for (let i = 0; i < 20; i++) history().redo();
        await settled();
        expect(recipe()).toEqual(end);
    });

    it('keeps at most 50 entries', async () => {
        for (let i = 0; i < 52; i++) history().editNetwork(reshuffleDataSeed);
        await settled();
        expect(history().past).toHaveLength(50);
    });

    it('joins edits with one merge key and drops a join that ends where it began', async () => {
        const start = recipe();
        await edit((r) => setNoise(r, 5), 'noise');
        await edit((r) => setNoise(r, 9), 'noise');
        expect(history().past).toHaveLength(1);
        expect(history().past[0].before).toEqual(start);
        await edit((r) => setNoise(r, start.data.noise), 'noise');
        expect(history().past).toHaveLength(0);
    });

    it('does not join across an undo', async () => {
        await edit((r) => setNoise(r, 5), 'noise');
        await edit(wider);
        history().undo();
        await settled();
        await edit((r) => setNoise(r, 9), 'noise');
        expect(history().past).toHaveLength(2);
    });

    it('commits nothing for an edit that changes nothing, even during a fast series', async () => {
        const commit = vi.spyOn(useTrainingStore.getState(), 'beginConfigChange');
        const layers = recipe().model.hiddenLayers;
        history().editNetwork((r) => setHiddenLayers(r, layers));
        expect(history().past).toHaveLength(0);
        expect(useTrainingStore.getState().pendingConfigSource).toBeNull();

        history().editNetwork((r) => stepHiddenLayerCount(r, 1));
        history().editNetwork((r) => setHiddenLayers(r, [...layers, 4]));
        await settled();
        expect(history().past).toHaveLength(1);
        commit.mockRestore();
    });

    it('drops the redo steps on a new edit', async () => {
        await edit(wider);
        history().undo();
        await settled();
        await edit(narrower);
        expect(history().future).toHaveLength(0);
    });

    it('ends when something else changes the recipe', async () => {
        await edit(wider);
        await usePlaygroundStore.getState().replaceDocument(DEFAULT_EXPERIMENT_DOCUMENT);
        expect(history().past).toHaveLength(0);
    });

    it('ends at once when the other change is still preparing', async () => {
        await edit(wider);
        const other = usePlaygroundStore.getState().editRecipe((r) => setNoise(r, 7));
        history().undo();
        await other;
        expect(recipe().data.noise).toBe(7);
        expect(history().past).toHaveLength(0);
    });

    it('ends when a rejected run is rolled back', async () => {
        const acknowledged = currentPreparedForTest()!;
        await edit(wider);
        usePlaygroundStore.getState().restoreAcknowledgedDocument(acknowledged);
        expect(history().past).toHaveLength(0);
    });

    it('stays through a change of view', async () => {
        await edit(wider);
        await usePlaygroundStore.getState()
            .editView((view) => ({ ...view, showTestData: !view.showTestData }));
        expect(history().past).toHaveLength(1);
    });

    it('is left as it was by a rejected edit', async () => {
        await edit(wider);
        const { past } = history();
        await edit((r) => toggleFeature(r, 'nope'));
        expect(history().past).toBe(past);
        expect(useTrainingStore.getState().configError).toContain('unknown feature');
    });
});
