import console from 'node:console';
import { performance } from 'node:perf_hooks';
import { describe, expect, it } from 'vitest';
import { Network } from '../network.js';
import type { NetworkConfig, TrainingConfig } from '../types.js';

const largeConfig: NetworkConfig = {
    inputSize: 100,
    hiddenLayers: [512, 512, 512],
    outputSize: 10,
    activation: 'tanh',
    outputActivation: 'sigmoid',
    weightInit: 'xavier',
    seed: 42,
};

const trainingConfig: TrainingConfig = {
    learningRate: 0.03,
    batchSize: 32,
    lossType: 'crossEntropy',
    optimizer: 'adam',
    momentum: 0.9,
    regularization: 'l2',
    regularizationRate: 0.01,
    gradientClip: 1.0,
};

const BASELINE_120_PERCENT_MAX_MS = {
    adamL2Clip: 4.76844,
    sgd: 1.6494,
} as const;

function expectFiniteArray(values: ArrayLike<number>): void {
    expect(values.length).toBeGreaterThan(0);
    for (let i = 0; i < values.length; i++) {
        expect(Number.isFinite(values[i])).toBe(true);
    }
}

function expectBenchmarkResult(net: Network, averageTime: number): void {
    const { buffer: weights, layerSizes } = net.getWeightsFlat();
    const biases = net.getBiasesFlat();
    const expectedWeights = 100 * 512 + 512 * 512 + 512 * 512 + 512 * 10;
    const expectedBiases = 512 + 512 + 512 + 10;
    const output = net.predict(new Array(largeConfig.inputSize).fill(0.25));

    expect(Number.isFinite(averageTime)).toBe(true);
    expect(averageTime).toBeGreaterThanOrEqual(0);
    expect(layerSizes).toEqual([100, 512, 512, 512, 10]);
    expect(weights).toHaveLength(expectedWeights);
    expect(biases).toHaveLength(expectedBiases);
    expect(output).toHaveLength(largeConfig.outputSize);
    expectFiniteArray(weights);
    expectFiniteArray(biases);
    expectFiniteArray(output);
}

describe('Network performance benchmark', () => {
    it('measures applyGradients execution time', { timeout: 60_000 }, () => {
        const net = new Network(largeConfig);
        const batchSize = 32;

        // Warm up
        for (let i = 0; i < 5; i++) {
            net.applyGradients(trainingConfig, batchSize);
        }

        const iterations = 50;
        const start = performance.now();
        for (let i = 0; i < iterations; i++) {
            net.applyGradients(trainingConfig, batchSize);
        }
        const end = performance.now();
        const averageTime = (end - start) / iterations;

        expectBenchmarkResult(net, averageTime);
        console.log('[invariants] adam: PASS');
        console.log(`Average applyGradients time (Adam, L2, Clip): ${averageTime.toFixed(4)}ms`);
        expect(averageTime).toBeLessThanOrEqual(BASELINE_120_PERCENT_MAX_MS.adamL2Clip);
    });

    it('measures applyGradients execution time (SGD zero-gradient adapter)', { timeout: 60_000 }, () => {
        const net = new Network(largeConfig);
        const batchSize = 32;
        const sgdConfig = { ...trainingConfig, optimizer: 'sgd' as const, regularization: 'none' as const, gradientClip: null };

        // Warm up
        for (let i = 0; i < 5; i++) {
            net.applyGradients(sgdConfig, batchSize);
        }

        const iterations = 50;
        const start = performance.now();
        for (let i = 0; i < iterations; i++) {
            net.applyGradients(sgdConfig, batchSize);
        }
        const end = performance.now();
        const averageTime = (end - start) / iterations;

        expectBenchmarkResult(net, averageTime);
        console.log('[invariants] sgd: PASS');
        console.log(`Average applyGradients time (SGD zero-gradient adapter): ${averageTime.toFixed(4)}ms`);
        expect(averageTime).toBeLessThanOrEqual(BASELINE_120_PERCENT_MAX_MS.sgd);
    });
});
