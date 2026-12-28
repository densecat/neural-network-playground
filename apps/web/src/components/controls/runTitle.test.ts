import { describe, expect, it } from 'vitest';
import {
    DEFAULT_EXPERIMENT_DOCUMENT,
    EXPERIMENT_MEMORY_MAX_TITLE_CODE_POINTS,
    PREPARED_PRESETS,
} from '@nn-playground/shared';
import type { ExperimentRunRecordV2, PreparedExperimentDocumentV2 } from '@nn-playground/shared';
import { createDefaultRunTitle } from './runTitle.ts';

function preset(id: (typeof PREPARED_PRESETS)[number]['id']): PreparedExperimentDocumentV2 {
    const entry = PREPARED_PRESETS.find((candidate) => candidate.id === id);
    if (!entry) throw new Error(`Missing preset ${id}`);
    return entry.prepared;
}

function snapshotAt(
    prepared: PreparedExperimentDocumentV2,
    step: number,
): ExperimentRunRecordV2['snapshot'] {
    const sampleCount = prepared.document.recipe.data.sampleCount;
    const trainCount = Math.floor(sampleCount * prepared.document.recipe.data.trainFraction);
    const model = { generationId: 1, revision: step, step, epoch: 0 };
    const evaluation = {
        evaluationId: 1,
        trigger: 'save' as const,
        model,
        dataset: {
            generatorVersion: 2,
            datasetKey: prepared.identities.datasetKey,
            trainCount,
            testCount: sampleCount - trainCount,
        },
        objectiveKey: prepared.identities.objectiveKey,
        train: {
            basis: { kind: 'full-split' as const, split: 'train' as const, sampleCount: trainCount, populationCount: trainCount },
            values: { dataLoss: 0.4 },
        },
        test: {
            basis: { kind: 'full-split' as const, split: 'test' as const, sampleCount: sampleCount - trainCount, populationCount: sampleCount - trainCount },
            values: { dataLoss: 0.5 },
        },
        objective: { regularizationPenalty: 0, trainTotalObjective: 0.4 },
    };
    return { model, evaluation, trendHistory: [], evaluationHistory: [evaluation] };
}

describe('createDefaultRunTitle', () => {
    it('names a saved run from its dataset, complete architecture, optimizer, and captured step', () => {
        const prepared = preset('xor-hidden');

        expect(createDefaultRunTitle(DEFAULT_EXPERIMENT_DOCUMENT.recipe, snapshotAt(prepared, 400)))
            .toBe('Circle · 2-4-4-1 · SGD · step 400');
    });

    it('derives the output width from the multiclass recipe contract', () => {
        const prepared = preset('three-class-clusters');

        expect(createDefaultRunTitle(prepared.document.recipe, snapshotAt(prepared, 12)))
            .toBe('Three-class clusters · 2-6-6-3 · SGD · step 12');
    });

    it.each([
        [{ kind: 'sgd' }, 'SGD'],
        [{ kind: 'sgd-momentum', momentum: 0.9 }, 'SGD + momentum'],
        [{ kind: 'adam', beta1: 0.9, beta2: 0.999, epsilon: 1e-8 }, 'Adam'],
    ] as const)('labels the $1 optimizer so otherwise identical runs differ', (optimizer, label) => {
        const { recipe } = DEFAULT_EXPERIMENT_DOCUMENT;
        const title = createDefaultRunTitle(
            { ...recipe, training: { ...recipe.training, optimizer } },
            snapshotAt(preset('xor-hidden'), 910),
        );

        expect(title).toBe(`Circle · 2-4-4-1 · ${label} · step 910`);
    });

    it('keeps the widest possible default title within the saved-title limit', () => {
        const { recipe } = DEFAULT_EXPERIMENT_DOCUMENT;
        const datasets = [
            'circle', 'xor', 'gauss', 'spiral', 'moons', 'checkerboard', 'rings', 'heart',
            'three-class-clusters', 'reg-plane', 'reg-gauss',
        ] as const;

        for (const dataset of datasets) {
            const title = createDefaultRunTitle(
                {
                    ...recipe,
                    inputs: { featureIds: ['x', 'y', 'xSquared', 'ySquared', 'xy', 'sinX', 'sinY', 'cosX', 'cosY'] },
                    model: { ...recipe.model, hiddenLayers: [16, 16, 16, 16, 16, 16] },
                    training: { ...recipe.training, optimizer: { kind: 'sgd-momentum', momentum: 0.9 } },
                    // Only the dataset label varies; the multiclass kind keeps the widest output.
                    task: { kind: 'multiclass-classification', dataset },
                } as typeof recipe,
                snapshotAt(preset('xor-hidden'), Number.MAX_SAFE_INTEGER),
            );

            expect(title).toContain('9-16-16-16-16-16-16-3 · SGD + momentum');
            expect(Array.from(title).length).toBeLessThanOrEqual(EXPERIMENT_MEMORY_MAX_TITLE_CODE_POINTS);
        }
    });
});
