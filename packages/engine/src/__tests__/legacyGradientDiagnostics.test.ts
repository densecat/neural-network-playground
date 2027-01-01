import { describe, expect, it } from 'vitest';
import { Network, NonFiniteNumericalError, type TrainingConfig } from '../index.js';

describe('legacy regularized gradient diagnostics', () => {
    it.each([
        ['weightGradients[0][0]', 1e308, 2, Number.MIN_VALUE, false],
        ['penaltyGradient[0][0]', 1e308, 2, 1, false],
        ['combinedGradient[0][0]', 7e307, 1, 1, true],
    ] as const)('reports %s without committing an Adam update', (path, weight, rate, count, useData) => {
        const net = new Network({
            inputSize: 1, hiddenLayers: [], outputSize: 1, activation: 'linear',
            outputActivation: 'linear', weightInit: 'zeros', seed: 1,
        });
        net.setWeight(0, 0, 0, weight);
        if (useData) {
            net.forward([1]);
            net.backward([0], 'mse');
        }
        const training: TrainingConfig = {
            learningRate: 0.1, batchSize: 1, lossType: 'mse', optimizer: 'adam',
            momentum: 0, regularization: 'l2', regularizationRate: rate, gradientClip: null,
        };
        const before = net.createCheckpoint();
        const recent = net.getRecentGradientSnapshot();

        expect(() => net.applyGradients(training, count)).toThrow(
            expect.objectContaining({ name: NonFiniteNumericalError.name, path }),
        );
        expect(net.createCheckpoint()).toEqual(before);
        expect(net.getRecentGradientSnapshot()).toEqual(recent);
    });

    it.each([
        [1e-200, 5e-201],
        [1e200, 1],
    ])('clips regularized weights %s without squaring-range loss', (weight, cap) => {
        const net = new Network({
            inputSize: 1, hiddenLayers: [], outputSize: 1, activation: 'linear',
            outputActivation: 'linear', weightInit: 'zeros', seed: 1,
        });
        net.setWeight(0, 0, 0, weight);
        net.applyGradients({
            learningRate: 0.1, batchSize: 1, lossType: 'mse', optimizer: 'sgd',
            momentum: 0, regularization: 'l2', regularizationRate: 1, gradientClip: cap,
        }, 1);

        expect(net.getRecentGradientSnapshot().weightGradients[0][0][0] / cap).toBeCloseTo(1, 14);
    });
});
