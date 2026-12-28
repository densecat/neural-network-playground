import { describe, expect, it } from 'vitest';
import {
    DEFAULT_EXPERIMENT_DOCUMENT,
    PREPARED_PRESETS,
    validateExperimentDocument,
    type ExperimentDocumentV2,
    type ValidatedStandardExperimentRecipeV2,
} from '@nn-playground/shared';
import {
    getRecipeDrift,
} from './recipeIdentity.ts';

function makeRecipe(
    edit?: (document: ExperimentDocumentV2) => void,
): ValidatedStandardExperimentRecipeV2 {
    const document = structuredClone(DEFAULT_EXPERIMENT_DOCUMENT) as ExperimentDocumentV2;
    edit?.(document);
    const result = validateExperimentDocument(document);
    if (!result.ok) throw new Error(result.issues.map((issue) => issue.message).join('; '));
    return result.value.recipe;
}

describe('recipe identity drift', () => {
    it('uses exact fingerprints for trained/current drift instead of fragment equality', () => {
        const sameRecipe = makeRecipe();
        const trained = PREPARED_PRESETS[0].prepared.identities.recipeFingerprint;
        const current = PREPARED_PRESETS[1].prepared.identities.recipeFingerprint;

        const drift = getRecipeDrift(sameRecipe, sameRecipe, 3, {
            trainedRecipeFingerprint: trained,
            currentRecipeFingerprint: current,
        });

        expect(drift.hasDrift).toBe(true);
        expect(drift.headline).toBe('Current recipe differs from trained snapshot.');

        const differentRecipe = makeRecipe((document) => {
            document.recipe.training.learningRate = 0.2;
        });
        expect(getRecipeDrift(sameRecipe, differentRecipe, 3, {
            trainedRecipeFingerprint: trained,
            currentRecipeFingerprint: trained,
        }).hasDrift).toBe(false);
    });

    it('reports no drift for identical validated recipes', () => {
        const current = makeRecipe();
        const drift = getRecipeDrift(current, makeRecipe());

        expect(drift.hasDrift).toBe(false);
        expect(drift.items).toEqual([]);
        expect(drift.groupLabels).toEqual([]);
        expect(drift.resolution).toBe('Evidence is aligned with the current recipe.');
    });

    it('detects data, feature, network, and training changes with readable labels', () => {
        const trained = makeRecipe();
        const current = makeRecipe((document) => {
            document.recipe.task.dataset = 'xor';
            document.recipe.data.seed = 99;
            document.recipe.inputs.featureIds = ['x', 'y', 'xSquared'];
            document.recipe.model.hiddenLayers = [8, 4];
            document.recipe.training.learningRate = 0.1;
        });

        const drift = getRecipeDrift(trained, current);

        expect(drift.hasDrift).toBe(true);
        expect(drift.headline).toBe('Current recipe differs from trained snapshot.');
        expect(drift.groupLabels).toEqual(['Dataset', 'Features', 'Network', 'Training']);
        expect(drift.items.map((item) => item.label)).toEqual([
            'Dataset',
            'Data seed',
            'Active features',
            'Input size',
            'Hidden layers',
            'Learning rate',
        ]);
        expect(drift.visibleItems.map((item) => item.label)).toEqual([
            'Dataset',
            'Data seed',
            'Active features',
        ]);
        expect(drift.remainingCount).toBe(3);
        expect(drift.items.find((item) => item.label === 'Hidden layers')).toMatchObject({
            snapshotValue: '4 x 4',
            currentValue: '8 x 4',
        });
    });
});
