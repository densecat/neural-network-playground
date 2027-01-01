import { afterEach, describe, expect, it, vi } from 'vitest';
import { PRNG } from '@nn-playground/engine';
import {
    PREPARED_PRESETS, WORKER_PROTOCOL_VERSION, prepareExperimentDocument,
} from '@nn-playground/shared';

vi.hoisted(() => {
    Object.defineProperty(globalThis, 'postMessage', { configurable: true, writable: true, value: vi.fn() });
});
vi.mock('comlink', () => ({ expose: vi.fn() }));

import { workerApi } from './training.worker.ts';

let requestId = 80_000;

function requestForPrepared(prepared: (typeof PREPARED_PRESETS)[number]['prepared']) {
    return {
        type: 'initialize-experiment' as const,
        protocolVersion: WORKER_PROTOCOL_VERSION,
        requestId: requestId++,
        document: prepared.document,
        claimedIdentities: prepared.identities,
    };
}

afterEach(() => {
    vi.restoreAllMocks();
});

describe('Backprop previews', () => {
    async function initializeBatchSize(batchSize: number) {
        const { document } = PREPARED_PRESETS.find((p) => p.id === 'circle-one-layer')!.prepared;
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
