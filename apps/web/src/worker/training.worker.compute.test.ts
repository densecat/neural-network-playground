import { afterEach, describe, expect, it, vi } from 'vitest';
import { Network } from '@nn-playground/engine';
import {
    DEFAULT_DEMAND, PREPARED_PRESETS, WORKER_PROTOCOL_VERSION,
} from '@nn-playground/shared';

vi.hoisted(() => {
    Object.defineProperty(globalThis, 'postMessage', { configurable: true, writable: true, value: vi.fn() });
});
vi.mock('comlink', () => ({ expose: vi.fn() }));

import { workerApi } from './training.worker.ts';

let requestId = 80_000;

function request(id: string) {
    const { prepared } = PREPARED_PRESETS.find((p) => p.id === id)!;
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
