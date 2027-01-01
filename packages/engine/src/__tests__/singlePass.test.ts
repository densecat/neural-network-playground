import { describe, expect, it, vi } from 'vitest';
import { compileObjective, Network, NonFiniteNumericalError, type NetworkConfig } from '../index.js';

function classifier(multiclass: boolean, overrides: Partial<NetworkConfig> = {}) {
    const network = new Network({
        inputSize: 1, hiddenLayers: [], outputSize: multiclass ? 3 : 1,
        activation: 'linear', outputActivation: multiclass ? 'softmax' : 'sigmoid',
        weightInit: 'zeros', seed: 42, ...overrides,
    });
    const objective = compileObjective({
        dataLoss: multiclass
            ? { kind: 'categorical-cross-entropy-with-logits' }
            : { kind: 'binary-cross-entropy-with-logits' },
        penalty: { kind: 'l2', applyTo: 'weights', coefficient: 0.01 },
        reduction: 'mean-per-sample',
    }, network.config);
    return { network, objective };
}

describe('single-pass Float64 classification', () => {
    it.each([false, true])('preserves the exact loss and first-winner policy (softmax=%s)', (multi) => {
        const { network, objective } = classifier(multi);
        const inputs = [[0], [-1e-11], [1e-11], [1000], [-1000]];
        const labels = multi ? [1, 2, 0, 0, 1] : [0, 1, 0, 0, 1];
        const targets = labels.map((v) => multi ? [0, 1, 2].map((k) => Number(k === v)) : [v]);
        network.setWeight(0, multi ? 1 : 0, 0, 1);
        const expected = network.evaluateObjective(inputs, targets, objective);
        const before = network.createCheckpoint();
        const penalty = vi.fn(objective.regularizationPenalty);
        const counts = new Uint32Array(multi ? 9 : 4).fill(17);
        const actual = network.evaluateObjective(inputs, targets, {
            ...objective, regularizationPenalty: penalty,
        }, counts);
        expect(actual).toEqual(expected);
        expect(actual.dataLoss).toBeGreaterThan(399); // logits ±1000, not clamped probabilities
        expect(penalty).toHaveBeenCalledOnce();
        // Binary 0.5 predicts 1. Softmax equal winners choose lowest index.
        expect([...counts]).toEqual(multi ? [0, 2, 0, 2, 0, 0, 1, 0, 0] : [0, 3, 2, 0]);
        expect(network.evaluateDataLoss(inputs, targets, objective, counts)).toBe(expected.dataLoss);
        expect([...counts].reduce((a, b) => a + b)).toBe(inputs.length);
        expect(network.createCheckpoint()).toEqual(before);
    });

    it('rejects malformed counts and non-finite evaluation before publishing a sample', () => {
        const { network, objective } = classifier(false);
        const counts = new Uint32Array(4);
        expect(() => network.evaluateDataLoss([[0]], [[0]], objective, new Uint32Array(9))).toThrow(RangeError);
        expect(() => network.evaluateDataLoss([[0]], [[0]], {
            ...objective, evaluateDataSample: () => Number.NaN,
        }, counts)).toThrow(NonFiniteNumericalError);
        expect([...counts]).toEqual([0, 0, 0, 0]);
    });
});
