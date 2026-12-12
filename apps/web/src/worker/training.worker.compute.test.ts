import { afterEach, describe, expect, it, vi } from 'vitest';
import { Network, PRNG } from '@nn-playground/engine';
import {
    DEFAULT_DEMAND, GRID_SIZE, PREPARED_PRESETS, WORKER_PROTOCOL_VERSION, prepareExperimentDocument,
} from '@nn-playground/shared';

vi.hoisted(() => {
    Object.defineProperty(globalThis, 'postMessage', { configurable: true, writable: true, value: vi.fn() });
});
vi.mock('comlink', () => ({ expose: vi.fn() }));

import { workerApi } from './training.worker.ts';

let requestId = 80_000;

function request(id: string) {
    const { prepared } = PREPARED_PRESETS.find((p) => p.id === id)!;
    return requestForPrepared(prepared);
}

function requestForPrepared(prepared: (typeof PREPARED_PRESETS)[number]['prepared']) {
    return {
        type: 'initialize-experiment' as const,
        protocolVersion: WORKER_PROTOCOL_VERSION,
        requestId: requestId++,
        document: prepared.document,
        claimedIdentities: prepared.identities,
    };
}

function countForwards() {
    // Count the internal Float64 kernel, not just calls to a public wrapper.
    return vi.spyOn(Network.prototype as unknown as {
        forwardInto(input: ArrayLike<number>): Float64Array;
    }, 'forwardInto');
}

afterEach(() => {
    vi.restoreAllMocks();
});

describe('paired evaluation computation', () => {
    it.each(PREPARED_PRESETS.map((p) => p.id))('uses one prediction per example for %s', async (id) => {
        workerApi.updateDemand({ ...DEFAULT_DEMAND, needDecisionBoundary: false, needNeuronGrids: false });
        const initialized = await workerApi.initializeExperimentV2(request(id));
        const original = initialized.evidence.latestEvaluation!;
        const kernel = countForwards();
        const { evidence } = await workerApi.forceEvaluationV2('stop-condition');
        const pair = evidence.latestEvaluation!;
        expect(pair).toEqual({ ...original, evaluationId: original.evaluationId + 1, trigger: 'stop-condition' });
        expect(kernel).toHaveBeenCalledTimes(pair.train.basis.sampleCount + pair.test.basis.sampleCount);
    });
});

describe('three-class projection passes', () => {
    it.each([
        [true, true], [false, true], [true, false], [false, false],
    ])('projects each requested point once (boundary %s, neurons %s)', async (boundary, neurons) => {
        workerApi.updateDemand({
            ...DEFAULT_DEMAND, needDecisionBoundary: boundary, needNeuronGrids: neurons,
            needActivationHistograms: false, needLayerStats: false, gridInterval: 1,
        });
        const kernel = countForwards();
        const { snapshot, artifacts, evidence } = await workerApi.initializeExperimentV2(request('three-class-clusters'));
        const n = GRID_SIZE ** 2;
        expect(snapshot.outputGrid).toHaveLength(0);
        expect(Boolean(snapshot.multiclassBoundary)).toBe(boundary);
        expect(Boolean(snapshot.neuronGrids)).toBe(neurons);
        expect(artifacts?.decisionBoundary?.model).toEqual(boundary ? evidence.latestEvaluation!.model : undefined);
        expect(artifacts?.neuronGrids?.model).toEqual(neurons ? evidence.latestEvaluation!.model : undefined);
        if (neurons) expect(snapshot.neuronGrids).toHaveLength((6 + 6 + 3) * n);
        if (boundary) expect(snapshot.multiclassBoundary?.confidenceGrid).toHaveLength(n);
        expect(kernel).toHaveBeenCalledTimes(300 + (boundary || neurons ? n : 0));
    });
});

describe('Backprop previews', () => {
    it.each(['circle-one-layer', 'regression-plane', 'three-class-clusters'])(
        'collects preview signals during the same update for %s', async (id) => {
            workerApi.updateDemand({ ...DEFAULT_DEMAND, needDecisionBoundary: false, needNeuronGrids: false });
            await workerApi.initializeExperimentV2(request(id));
            const forwards = countForwards();
            const backwards = vi.spyOn(Network.prototype as unknown as {
                backwardCompiled(...args: unknown[]): void;
            }, 'backwardCompiled');
            const { basis, explanation } = await workerApi.getBackpropExplanationV2();
            expect(explanation.layers[0].meanAbsErrorSignal).toBeGreaterThan(0);
            expect(explanation.batchSize).toBe(basis.sampleCount);
            expect(forwards).toHaveBeenCalledTimes(2 * basis.sampleCount); // update + post-update loss
            expect(backwards).toHaveBeenCalledTimes(basis.sampleCount);
        },
    );

    async function initializeBatchSize(batchSize: number) {
        const { document } = request('circle-one-layer');
        const next = await prepareExperimentDocument({
            ...document,
            recipe: {
                ...document.recipe,
                training: { ...document.recipe.training, batchSize },
            },
        });
        if (!next.ok) throw new Error(JSON.stringify(next.issues));
        await workerApi.initializeExperimentV2(requestForPrepared(next.value));
    }

    it('rejects a batch larger than the training population before preview', async () => {
        await expect(initializeBatchSize(151)).rejects.toThrow(/cannot exceed the derived training population/);
    });

    it('does not suggest another step at full-batch size', async () => {
        await initializeBatchSize(150);
        const initial = await workerApi.getBackpropExplanationV2();
        expect(initial.basis).toMatchObject({ populationCount: 150, sampleCount: 150 });
        const shuffle = vi.spyOn(PRNG.prototype, 'shuffle');
        for (let step = 1; step <= 2; step++) {
            await workerApi.stepExperimentV2(1);
            shuffle.mockClear();
            await expect(workerApi.getBackpropExplanationV2()).rejects.toThrow(
                /every full-batch step ends an epoch.*before the first step.*smaller batch/i,
            );
            expect(shuffle).not.toHaveBeenCalled();
        }
    });

    it('keeps one-step recovery when a new epoch actually has a tail batch', async () => {
        await initializeBatchSize(149);
        await workerApi.stepExperimentV2(1);
        expect((await workerApi.getBackpropExplanationV2()).basis.sampleCount).toBe(1);
        await workerApi.stepExperimentV2(1);
        await expect(workerApi.getBackpropExplanationV2()).rejects.toThrow(/step once before previewing/i);
        await workerApi.stepExperimentV2(1);
        expect((await workerApi.getBackpropExplanationV2()).basis.sampleCount).toBe(1);
    });
});
