import { describe, expect, it } from 'vitest';
import {
    compileObjective,
    Network,
    NonFiniteNumericalError,
    type CompiledTrainingContractV2,
    type NetworkConfig,
    type ObjectiveSpecV2,
    type OptimizerSpecV2,
    type TrainingConfig,
} from '../index.js';

const regressionObjective: ObjectiveSpecV2 = {
    dataLoss: { kind: 'mean-squared-error' },
    penalty: { kind: 'none' },
    reduction: 'mean-per-sample',
};

function makeNetwork(overrides: Partial<NetworkConfig> = {}): Network {
    return new Network({
        inputSize: 1,
        hiddenLayers: [],
        outputSize: 1,
        activation: 'linear',
        outputActivation: 'linear',
        weightInit: 'zeros',
        seed: 1,
        ...overrides,
    });
}

function compileTraining(
    network: Network,
    objectiveSpec: ObjectiveSpecV2,
    options: {
        learningRate?: number;
        optimizer?: OptimizerSpecV2;
        gradientClipping?: CompiledTrainingContractV2['gradientClipping'];
    } = {},
): CompiledTrainingContractV2 {
    return {
        learningRate: options.learningRate ?? 1,
        batchSize: 1,
        schedule: { kind: 'constant' },
        optimizer: options.optimizer ?? { kind: 'sgd' },
        gradientClipping: options.gradientClipping ?? { kind: 'none' },
        objective: compileObjective(objectiveSpec, network.config),
    };
}

function snapshotNorm(snapshot: {
    weightGradients: number[][][];
    biasGradients: number[][];
}): number {
    let squaredNorm = 0;
    for (const layer of snapshot.weightGradients) {
        for (const neuron of layer) {
            for (const gradient of neuron) squaredNorm += gradient * gradient;
        }
    }
    for (const layer of snapshot.biasGradients) {
        for (const gradient of layer) squaredNorm += gradient * gradient;
    }
    return Math.sqrt(squaredNorm);
}

describe('Network V2 objective-gradient updates', () => {
    it('adds the L2 gradient before clipping the complete objective gradient', () => {
        const network = new Network({
            inputSize: 1,
            hiddenLayers: [],
            outputSize: 1,
            activation: 'linear',
            outputActivation: 'linear',
            weightInit: 'zeros',
            seed: 1,
        });
        network.setWeight(0, 0, 0, 100);
        const objective = compileObjective({
            dataLoss: { kind: 'mean-squared-error' },
            penalty: { kind: 'l2', coefficient: 1, applyTo: 'weights' },
            reduction: 'mean-per-sample',
        }, network.config);
        const training: CompiledTrainingContractV2 = {
            learningRate: 1,
            batchSize: 1,
            schedule: { kind: 'constant' },
            optimizer: { kind: 'sgd' },
            gradientClipping: {
                kind: 'global-norm',
                maximumNorm: 0.01,
                scope: 'total-objective-gradient',
            },
            objective,
        };

        const result = network.trainBatchV2([[0]], [[0]], training);

        expect(result.objective).toEqual({
            dataLoss: 0,
            regularizationPenalty: 5000,
            totalObjective: 5000,
        });
        expect(result.gradients).toEqual({
            dataGradientNorm: 0,
            penaltyGradientNorm: 100,
            totalGradientNorm: 100,
            clippedGradientNorm: 0.01,
            clipScale: 0.0001,
        });
        expect(network.getWeight(0, 0, 0)).toBeCloseTo(99.99, 12);
    });

    it.each([
        ['SGD', { kind: 'sgd' }],
        ['momentum', { kind: 'sgd-momentum', momentum: 0.9 }],
        ['Adam', { kind: 'adam', beta1: 0.9, beta2: 0.999, epsilon: 1e-8 }],
    ] as const)('captures the exact clipped weight and bias gradients for %s', (_name, optimizer) => {
        const network = makeNetwork();
        network.setBias(0, 0, 1);
        const training = compileTraining(network, regressionObjective, {
            optimizer,
            gradientClipping: {
                kind: 'global-norm',
                maximumNorm: 0.01,
                scope: 'total-objective-gradient',
            },
        });

        const result = network.trainBatchV2([[1]], [[0]], training);
        const snapshot = network.getRecentGradientSnapshot();

        expect(snapshot.revision).toBe(result.revision);
        expect(snapshot.weightGradients[0][0][0]).not.toBe(0);
        expect(snapshot.biasGradients[0][0]).not.toBe(0);
        expect(snapshotNorm(snapshot)).toBeCloseTo(0.01, 12);

        snapshot.weightGradients[0][0][0] = 999;
        snapshot.biasGradients[0][0] = 999;
        expect(snapshotNorm(network.getRecentGradientSnapshot())).toBeCloseTo(0.01, 12);
    });

    it('reduces accumulated gradients by sample count rather than output width', () => {
        const network = makeNetwork({ outputSize: 3, outputActivation: 'softmax' });
        const training = compileTraining(network, {
            dataLoss: { kind: 'categorical-cross-entropy-with-logits' },
            penalty: { kind: 'none' },
            reduction: 'mean-per-sample',
        });

        const result = network.trainBatchV2([[1]], [[1, 0, 0]], training);

        expect(result.sampleCount).toBe(1);
        expect(result.objective.dataLoss).toBeCloseTo(Math.log(3), 12);
        expect(network.getWeight(0, 0, 0)).toBeCloseTo(2 / 3, 12);
        expect(network.getWeight(0, 1, 0)).toBeCloseTo(-1 / 3, 12);
        expect(network.getWeight(0, 2, 0)).toBeCloseTo(-1 / 3, 12);
        expect(network.getBias(0, 0)).toBeCloseTo(2 / 3, 12);
        expect(network.getBias(0, 1)).toBeCloseTo(-1 / 3, 12);
        expect(network.getBias(0, 2)).toBeCloseTo(-1 / 3, 12);
    });

    it('uses the compiled binary logits loss and delta at extreme logits', () => {
        const network = makeNetwork({ outputActivation: 'sigmoid' });
        network.setBias(0, 0, 1000);
        const training = compileTraining(network, {
            dataLoss: { kind: 'binary-cross-entropy-with-logits' },
            penalty: { kind: 'none' },
            reduction: 'mean-per-sample',
        });

        const result = network.trainBatchV2([[0]], [[0]], training);

        expect(result.objective.dataLoss).toBe(1000);
        expect(Number.isFinite(result.objective.totalObjective)).toBe(true);
        expect(network.getRecentGradientSnapshot().biasGradients[0][0]).toBe(1);
        expect(network.getBias(0, 0)).toBe(999);
    });

    it('uses the compiled categorical logits loss and delta at extreme logits', () => {
        const network = makeNetwork({ outputSize: 3, outputActivation: 'softmax' });
        network.setBias(0, 0, 1000);
        network.setBias(0, 1, 0);
        network.setBias(0, 2, -1000);
        const training = compileTraining(network, {
            dataLoss: { kind: 'categorical-cross-entropy-with-logits' },
            penalty: { kind: 'none' },
            reduction: 'mean-per-sample',
        });

        const result = network.trainBatchV2([[0]], [[0, 1, 0]], training);

        expect(result.objective.dataLoss).toBe(1000);
        expect(Number.isFinite(result.objective.totalObjective)).toBe(true);
        expect(network.getRecentGradientSnapshot().biasGradients[0]).toEqual([1, -1, 0]);
        expect(network.getBiases()[0]).toEqual([999, 1, -1000]);
    });

    it('advances model revision for setters and updates while step advances only for updates', () => {
        const network = makeNetwork();
        const training = compileTraining(network, regressionObjective, { learningRate: 0.1 });

        expect(network.getRevision()).toBe(0);
        expect(network.getStep()).toBe(0);

        network.setWeight(0, 0, 0, 0.25);
        expect(network.getRevision()).toBe(1);
        expect(network.getStep()).toBe(0);
        network.setBias(0, 0, -0.5);
        expect(network.getRevision()).toBe(2);
        expect(network.getStep()).toBe(0);

        const first = network.trainBatchV2([[1]], [[0]], training);
        expect(first).toMatchObject({ revision: 3, step: 1, sampleCount: 1 });
        expect(network.getRevision()).toBe(3);
        expect(network.getStep()).toBe(1);

        const second = network.trainBatchIndexedV2(
            [[1], [2]],
            [[0], [1]],
            new Uint32Array([1, 0]),
            0,
            1,
            training,
        );
        expect(second).toMatchObject({ revision: 4, step: 2, sampleCount: 1 });
        expect(network.getRecentGradientSnapshot().revision).toBe(4);

        network.setBias(0, 0, network.getBias(0, 0) + 1);
        expect(network.getRevision()).toBe(5);
        expect(network.getStep()).toBe(2);
        expect(network.getRecentGradientSnapshot().revision).toBe(4);
    });

    it('measures post-update batch loss for the returned model while preserving pre-update objective evidence', () => {
        const network = makeNetwork();
        const training = compileTraining(network, regressionObjective, { learningRate: 1 });

        const result = network.trainBatchV2([[1]], [[1]], training);
        const postUpdateDataLoss = network.evaluateDataLoss(
            [[1]],
            [[1]],
            training.objective,
        );

        expect(result.objective.dataLoss).toBe(1);
        expect(result.postUpdateDataLoss).toBe(9);
        expect(result.postUpdateDataLoss).toBe(postUpdateDataLoss);
        expect(result.postUpdateDataLoss).not.toBe(result.objective.dataLoss);
        expect(result).toMatchObject({
            revision: network.getRevision(),
            step: network.getStep(),
        });
    });

    it('clears partial accumulators when compiled objective validation aborts a batch', () => {
        const failedThenValid = makeNetwork({ outputActivation: 'sigmoid' });
        const clean = makeNetwork({ outputActivation: 'sigmoid' });
        const objective: ObjectiveSpecV2 = {
            dataLoss: { kind: 'binary-cross-entropy-with-logits' },
            penalty: { kind: 'none' },
            reduction: 'mean-per-sample',
        };
        const failedTraining = compileTraining(failedThenValid, objective, { learningRate: 0.1 });
        const cleanTraining = compileTraining(clean, objective, { learningRate: 0.1 });

        expect(() => failedThenValid.trainBatchV2(
            [[1], [1]],
            [[1], [0.5]],
            failedTraining,
        )).toThrow(RangeError);
        expect(failedThenValid.getStep()).toBe(0);
        expect(failedThenValid.getRevision()).toBe(0);

        failedThenValid.trainBatchV2([[1]], [[0]], failedTraining);
        clean.trainBatchV2([[1]], [[0]], cleanTraining);

        expect(failedThenValid.getWeights()).toEqual(clean.getWeights());
        expect(failedThenValid.getBiases()).toEqual(clean.getBiases());
    });

    it('rejects a mutated compiled penalty outside the canonical coefficient bound without mutation', () => {
        const network = makeNetwork();
        network.setWeight(0, 0, 0, 3);
        const training = compileTraining(network, {
            dataLoss: { kind: 'mean-squared-error' },
            penalty: { kind: 'l2', coefficient: 0.5, applyTo: 'weights' },
            reduction: 'mean-per-sample',
        }, { learningRate: 0.1 });
        network.trainBatchV2([[1]], [[0]], training);
        const before = {
            weights: network.getWeights(),
            biases: network.getBiases(),
            step: network.getStep(),
            revision: network.getRevision(),
            recentGradient: network.getRecentGradientSnapshot(),
        };
        const mutablePenalty = training.objective.spec.penalty as {
            kind: 'l2';
            coefficient: number;
            applyTo: 'weights';
        };
        mutablePenalty.coefficient = 2;

        expect(() => network.trainBatchV2([[1]], [[0]], training)).toThrow(RangeError);

        expect(network.getWeights()).toEqual(before.weights);
        expect(network.getBiases()).toEqual(before.biases);
        expect(network.getStep()).toBe(before.step);
        expect(network.getRevision()).toBe(before.revision);
        expect(network.getRecentGradientSnapshot()).toEqual(before.recentGradient);
    });

    it.each([
        ['first step', undefined, 1e156],
        ['corrected variance', undefined, 1e154],
        ['existing moments', { kind: 'adam', beta1: 0.9, beta2: 0.999, epsilon: 1e-8 }, 1e156],
        ['optimizer switch', { kind: 'sgd-momentum', momentum: 0.9 }, 1e156],
    ] as const)('rejects an overflowing Adam update atomically: %s', (_, previous, x) => {
        const optimizer = { kind: 'adam', beta1: 0.9, beta2: 0.999, epsilon: 1e-8 } as const;
        const network = makeNetwork();
        const control = makeNetwork();
        if (previous) {
            for (const model of [network, control]) {
                const warmup = compileTraining(model, regressionObjective, {
                    optimizer: previous,
                    learningRate: 0.1,
                });
                model.trainBatchV2([[0]], [[0.1]], warmup);
            }
        }
        const training = compileTraining(network, regressionObjective, { optimizer, learningRate: 0.1 });
        const before = network.createCheckpoint();
        const recent = network.getRecentGradientSnapshot();
        const revision = network.getRevision();

        // The bias update is finite, but the later weight has a finite gradient
        // whose second moment or bias correction overflows.
        expect(() => network.trainBatchV2([[x]], [[1]], training)).toThrow(NonFiniteNumericalError);
        expect(network.createCheckpoint()).toEqual(before);
        expect(network.getRecentGradientSnapshot()).toEqual(recent);
        expect(network.getRevision()).toBe(revision);

        expect(network.trainBatchV2([[0.25]], [[1]], training))
            .toEqual(control.trainBatchV2([[0.25]], [[1]], training));
        expect(network.createCheckpoint()).toEqual(control.createCheckpoint());
        expect(network.captureSessionState(optimizer)).toEqual(control.captureSessionState(optimizer));
    });

    it('checks legacy Adam moments after clipping and before committing any parameter', () => {
        const network = makeNetwork();
        const training: TrainingConfig = {
            learningRate: 0.1, batchSize: 1, lossType: 'mse', optimizer: 'adam',
            momentum: 0, regularization: 'none', regularizationRate: 0, gradientClip: null,
        };
        const before = network.createCheckpoint();
        expect(() => network.trainBatch([[1e156]], [[1]], training)).toThrow(NonFiniteNumericalError);
        expect(network.createCheckpoint()).toEqual(before);
        expect(network.getRevision()).toBe(0);
        network.trainBatch([[1e156]], [[1]], { ...training, gradientClip: 1 });
        expect(network.getStep()).toBe(1);
        expect(network.createCheckpoint().vWeights[0][0]).toBeCloseTo(0.001, 12);
    });

    it.each([
        [null, -3, -4],
        [2.5, -1.5, -2],
        [Number.MIN_VALUE, -0, -0],
    ] as const)('captures exact legacy Adam gradients with clip %s', (gradientClip, weight, bias) => {
        const network = makeNetwork({ inputSize: 2 });
        // The raw gradient has norm 5. At MIN_VALUE the scale underflows to
        // zero; multiplication must retain the sign of each nonzero input.
        network.trainBatch([[0.75, 0]], [[2]], {
            learningRate: 0.1, batchSize: 1, lossType: 'mse', optimizer: 'adam',
            momentum: 0, regularization: 'none', regularizationRate: 0, gradientClip,
        });
        const recent = network.getRecentGradientSnapshot();
        expect(recent.weightGradients[0][0][0]).toBe(weight);
        expect(recent.weightGradients[0][0][1]).toBe(0);
        expect(recent.biasGradients[0][0]).toBe(bias);
        expect(network.getWeightGrads()).toEqual([[[0, 0]]]);
        expect(network.getBiasGrads()).toEqual([[0]]);
    });

    it('preserves warm legacy Adam state through a late failure, retry and restore', () => {
        const training: TrainingConfig = {
            learningRate: 0.1, batchSize: 1, lossType: 'mse', optimizer: 'adam',
            momentum: 0, regularization: 'none', regularizationRate: 0, gradientClip: 2.5,
        };
        const network = makeNetwork({ inputSize: 2 });
        network.trainBatch([[0.75, 0]], [[2]], training);
        const checkpoint = network.createCheckpoint();
        const recent = network.getRecentGradientSnapshot();
        const control = makeNetwork({ inputSize: 2 });
        control.restoreCheckpoint(checkpoint);

        // The second weight is still zero, so only its proposed variance
        // overflows, after a finite bias and first weight have been staged.
        expect(() => network.trainBatch([[0.25, 1e156]], [[1]], { ...training, gradientClip: null }))
            .toThrow(NonFiniteNumericalError);
        expect(network.createCheckpoint()).toEqual(control.createCheckpoint());
        expect(network.getRecentGradientSnapshot()).toEqual(recent);
        expect(network.getRevision()).toBe(recent.revision);
        expect(network.getWeightGrads()).toEqual([[[0, 0]]]);
        expect(network.getBiasGrads()).toEqual([[0]]);

        const resume = (model: Network) => {
            model.applyGradients(training, 1);
            // A zero gradient must still decay the existing moments.
            expect(model.getWeight(0, 0, 0)).not.toBe(checkpoint.weights[0][0]);
            expect(snapshotNorm(model.getRecentGradientSnapshot())).toBe(0);
            model.trainBatch([[0.5, -1]], [[-3]], training);
            return model.createCheckpoint();
        };
        const expected = resume(control);
        expect(resume(network)).toEqual(expected);
        network.restoreCheckpoint(checkpoint);
        expect(resume(network)).toEqual(expected);
    });

    it('keeps every buffer intact when only the last Adam weight overflows', () => {
        const training: TrainingConfig = {
            learningRate: 0.1, batchSize: 1, lossType: 'mse', optimizer: 'adam',
            momentum: 0, regularization: 'none', regularizationRate: 0, gradientClip: null,
        };
        const network = makeNetwork({ hiddenLayers: [1] });
        // Two warm-up steps put used data in both the live and the draft buffers.
        network.trainBatch([[0]], [[1]], training);
        network.trainBatch([[0]], [[-1]], training);
        network.setWeight(0, 0, 0, 1e160);
        network.setWeight(1, 0, 0, 0);
        const checkpoint = network.createCheckpoint();
        const recent = network.getRecentGradientSnapshot();
        const control = makeNetwork({ hiddenLayers: [1] });
        control.restoreCheckpoint(checkpoint);

        expect(() => network.trainBatch([[1]], [[1]], training))
            .toThrow('adam.secondMoment');
        expect(network.createCheckpoint()).toEqual(checkpoint);
        expect(network.getRecentGradientSnapshot()).toEqual(recent);

        network.trainBatch([[1e-160]], [[1]], training);
        control.trainBatch([[1e-160]], [[1]], training);
        expect(network.createCheckpoint()).toEqual(control.createCheckpoint());
        expect(network.getRecentGradientSnapshot().weightGradients)
            .toEqual(control.getRecentGradientSnapshot().weightGradients);
    });

    it('starts from zero moments when a restored Adam checkpoint holds none', () => {
        const training: TrainingConfig = {
            learningRate: 0.1, batchSize: 1, lossType: 'mse', optimizer: 'adam',
            momentum: 0, regularization: 'none', regularizationRate: 0, gradientClip: null,
        };
        const bare = { ...makeNetwork().createCheckpoint(), activeOptimizer: 'adam' as const, optimizerStep: 3 };
        const zeros = () => [new Float64Array(1)];
        const network = makeNetwork();
        const control = makeNetwork();
        network.restoreCheckpoint(bare);
        control.restoreCheckpoint({
            ...bare, hasMomentumState: true, hasAdamState: true,
            mWeights: zeros(), mBiases: zeros(), vWeights: zeros(), vBiases: zeros(),
        });

        network.trainBatch([[1]], [[1]], training);
        control.trainBatch([[1]], [[1]], training);
        expect(network.createCheckpoint()).toEqual(control.createCheckpoint());
    });

    it('does not reject finite Adam values when their diagnostic sum overflows', () => {
        const network = makeNetwork();
        network.setWeight(0, 0, 0, 1e308);
        network.applyGradients({
            learningRate: 0.1, batchSize: 1, lossType: 'mse', optimizer: 'adam',
            momentum: 0, regularization: 'l2', regularizationRate: 1e-154, gradientClip: null,
        }, 1);

        const weight = network.getWeight(0, 0, 0);
        const variance = network.createCheckpoint().vWeights[0][0] / (1 - 0.999);
        expect(weight).toBe(1e308);
        expect(Number.isFinite(variance)).toBe(true);
        expect(weight + variance).toBe(Infinity);
        expect(network.getStep()).toBe(1);
    });

    it('preserves the legacy adapter while adding its L2 gradient exactly once', () => {
        const network = makeNetwork();
        network.setWeight(0, 0, 0, 10);
        const training: TrainingConfig = {
            learningRate: 0.1,
            batchSize: 1,
            lossType: 'mse',
            optimizer: 'sgd',
            momentum: 0,
            regularization: 'l2',
            regularizationRate: 0.5,
            gradientClip: null,
        };

        network.applyGradients(training, 1);

        expect(network.getWeight(0, 0, 0)).toBeCloseTo(9.5, 12);
        expect(network.getRecentGradientSnapshot().weightGradients[0][0][0]).toBe(5);
    });

    it('keeps legacy clipping scoped to the complete data-plus-penalty gradient', () => {
        const network = makeNetwork();
        network.setWeight(0, 0, 0, 100);
        const training: TrainingConfig = {
            learningRate: 1,
            batchSize: 1,
            lossType: 'mse',
            optimizer: 'sgd',
            momentum: 0,
            regularization: 'l2',
            regularizationRate: 1,
            gradientClip: 0.01,
        };

        network.applyGradients(training, 1);

        expect(network.getWeight(0, 0, 0)).toBeCloseTo(99.99, 12);
        expect(network.getRecentGradientSnapshot().weightGradients[0][0][0])
            .toBeCloseTo(0.01, 12);
    });

    it('clears earlier evidence and advances identity for a finite zero-gradient SGD update', () => {
        const network = makeNetwork();
        network.setWeight(0, 0, 0, 10);
        const withPenalty: TrainingConfig = {
            learningRate: 0.1,
            batchSize: 1,
            lossType: 'mse',
            optimizer: 'sgd',
            momentum: 0,
            regularization: 'l2',
            regularizationRate: 0.5,
            gradientClip: null,
        };
        network.applyGradients(withPenalty, 1);
        const weightAfterPenalty = network.getWeight(0, 0, 0);
        expect(network.getRecentGradientSnapshot().weightGradients[0][0][0]).toBe(5);

        network.applyGradients({
            ...withPenalty,
            regularization: 'none',
            regularizationRate: 0,
        }, 1);

        expect(network.getWeight(0, 0, 0)).toBe(weightAfterPenalty);
        expect(network.getStep()).toBe(2);
        expect(network.getRevision()).toBe(3);
        expect(network.getRecentGradientSnapshot()).toEqual({
            revision: 3,
            weightGradients: [[[0]]],
            biasGradients: [[0]],
        });
    });

    it('validates the complete legacy SGD gradient before mutating earlier layers', () => {
        const network = makeNetwork({ hiddenLayers: [1] });
        network.setWeight(0, 0, 0, 1);
        network.setWeight(1, 0, 0, Number.MIN_VALUE);
        network.setBias(1, 0, 1);
        network.forward([Number.MAX_VALUE]);
        network.backward([-1], 'mse');
        const accumulated = network.getWeightGrads();
        expect(accumulated[0][0][0]).not.toBe(0);
        expect(Number.isFinite(accumulated[0][0][0])).toBe(true);
        expect(accumulated[1][0][0]).toBe(Number.POSITIVE_INFINITY);
        const before = {
            weights: network.getWeights(),
            biases: network.getBiases(),
            step: network.getStep(),
            revision: network.getRevision(),
            recentGradient: network.getRecentGradientSnapshot(),
        };

        expect(() => network.applyGradients({
            learningRate: 0.1,
            batchSize: 1,
            lossType: 'mse',
            optimizer: 'sgd',
            momentum: 0,
            regularization: 'none',
            regularizationRate: 0,
            gradientClip: null,
        }, 1)).toThrow(/weightGradients\[1\]\[0\]/);

        expect(network.getWeights()).toEqual(before.weights);
        expect(network.getBiases()).toEqual(before.biases);
        expect(network.getStep()).toBe(before.step);
        expect(network.getRevision()).toBe(before.revision);
        expect(network.getRecentGradientSnapshot()).toEqual(before.recentGradient);
    });
});

describe('legacy plain SGD zero-gradient updates', () => {
    const training: TrainingConfig = {
        learningRate: 0.5, batchSize: 1, lossType: 'mse', optimizer: 'sgd',
        momentum: 0.9, regularization: 'none', regularizationRate: 0, gradientClip: null,
    };

    it.each(['adam', 'sgdMomentum', 'sgd'] as const)('clears evidence and advances after %s', optimizer => {
        const net = makeNetwork();
        net.trainBatch([[1]], [[1]], { ...training, optimizer });
        const before = net.createCheckpoint();
        expect(snapshotNorm(net.getRecentGradientSnapshot())).toBeGreaterThan(0);

        net.applyGradients(training, 32);
        expect(net.createCheckpoint()).toEqual({
            ...before, currentStep: 2, optimizerStep: optimizer === 'sgd' ? 2 : 1,
            activeOptimizer: 'sgd', hasMomentumState: false, hasAdamState: false,
            mWeights: [], mBiases: [], vWeights: [], vBiases: [],
        });
        expect(net.getRevision()).toBe(2);
        expect(net.getRecentGradientSnapshot()).toEqual({
            revision: 2, weightGradients: [[[0]]], biasGradients: [[0]],
        });
    });

    it('rejects an overflowing normalization reciprocal even with empty accumulators', () => {
        const net = makeNetwork();
        net.trainBatch([[1]], [[1]], { ...training, optimizer: 'adam' });
        const before = net.createCheckpoint();
        const recent = net.getRecentGradientSnapshot();
        expect(() => net.applyGradients(training, Number.MIN_VALUE)).toThrow(
            expect.objectContaining({ path: 'weightGradients[0][0]', value: Number.NaN }),
        );
        expect(net.createCheckpoint()).toEqual(before);
        expect(net.getRecentGradientSnapshot()).toEqual(recent);
        expect(net.getRevision()).toBe(recent.revision);
    });

    it('preserves signed zeros when every gradient underflows during normalization', () => {
        const net = makeNetwork({ inputSize: 2 });
        net.setWeight(0, 0, 0, -0);
        net.forward([1, -1]);
        net.backward([Number.MIN_VALUE], 'mse');
        net.applyGradients(training, 8);

        expect(net.getWeight(0, 0, 0)).toBe(-0);
        expect(net.getWeightGrads()[0][0][0]).toBe(-0);
        expect(net.getWeightGrads()[0][0][1]).toBe(0);
        expect(net.getBiasGrads()[0][0]).toBe(-0);
        expect(net.getRecentGradientSnapshot()).toEqual({
            revision: 2, weightGradients: [[[0, 0]]], biasGradients: [[0]],
        });
    });

    it('does not skip a lone final weight or bias gradient', () => {
        const net = makeNetwork({ hiddenLayers: [2] });
        net.setWeight(0, 1, 0, 2);
        // Opposite output deltas cancel the bias, not the last weight.
        net.trainBatch([[1], [-1]], [[1], [-1]], training);
        expect(net.getWeight(1, 0, 1)).toBe(2);
        expect(net.getRecentGradientSnapshot().weightGradients[1][0]).toEqual([0, -4]);

        const biasOnly = makeNetwork({ hiddenLayers: [2] });
        biasOnly.trainBatch([[1]], [[1]], training);
        expect(biasOnly.getBias(1, 0)).toBe(1);
        expect(biasOnly.getRecentGradientSnapshot().biasGradients).toEqual([[0, 0], [-2]]);
    });
});

describe('Network V2 objective evidence', () => {
    it('uses the same true-MSE data loss for training, evaluation, and prediction trace', () => {
        const network = makeNetwork();
        network.setWeight(0, 0, 0, 2);
        network.setBias(0, 0, 1);
        const inputs = [[2], [3]];
        const targets = [[4], [8]];
        const objectiveSpec: ObjectiveSpecV2 = {
            dataLoss: { kind: 'mean-squared-error' },
            penalty: { kind: 'l2', coefficient: 0.5, applyTo: 'weights' },
            reduction: 'mean-per-sample',
        };
        const objective = compileObjective(objectiveSpec, network.config);
        const training = compileTraining(network, objectiveSpec, { learningRate: 0.1 });
        const trainingNetwork = Network.deserialize(network.serialize());

        const dataLoss = network.evaluateDataLoss(inputs, targets, objective);
        const breakdown = network.evaluateObjective(inputs, targets, objective);
        const trace = network.tracePredictionV2(inputs[0], targets[0], objective);
        const trainingResult = trainingNetwork.trainBatchV2(inputs, targets, training);

        expect(dataLoss).toBe(1);
        expect(breakdown).toEqual({
            dataLoss: 1,
            regularizationPenalty: 1,
            totalObjective: 2,
        });
        expect(trainingResult.objective).toEqual(breakdown);
        expect(trace.sampleDataLoss).toBe(1);
        expect(trace.regularizationPenalty).toBe(1);
        expect(trace.output).toEqual([5]);
        expect(trace.layers[0].activations).toEqual([5]);
        expect('totalObjective' in trace).toBe(false);
    });

    it('probes the complete training objective and distinguishes samples from parameter positions', () => {
        const network = makeNetwork({ inputSize: 2 });
        network.setWeight(0, 0, 0, 0.25);
        network.setWeight(0, 0, 1, -0.5);
        network.setBias(0, 0, 0.1);
        const inputs = [[1, 0], [0, 1], [1, 1], [2, -1], [-1, 2]];
        const targets = [[0], [1], [0.5], [2], [-1]];
        const objectiveSpec: ObjectiveSpecV2 = {
            dataLoss: { kind: 'mean-squared-error' },
            penalty: { kind: 'l2', coefficient: 0.25, applyTo: 'weights' },
            reduction: 'mean-per-sample',
        };
        const training = compileTraining(network, objectiveSpec, { learningRate: 0.1 });
        const expectedCenter = network.evaluateObjective(
            inputs.slice(0, 3),
            targets.slice(0, 3),
            training.objective,
        ).totalObjective;

        const probe = network.probeObjectiveLandscape(inputs, targets, training, {
            gridSize: 7,
            maxSamples: 3,
            radius: 0.1,
        });

        expect(probe.basis).toBe('training-objective');
        expect(probe.sampleCount).toBe(3);
        expect(probe.parameterPositionCount).toBe(49);
        expect(probe.objectives).toHaveLength(49);
        expect(probe.centerObjective).toBeCloseTo(expectedCenter, 6);
    });

    it('rejects non-finite projected objective cells without mutating the live model', () => {
        const network = makeNetwork({ inputSize: 2 });
        network.setWeight(0, 0, 0, 1e21);
        const before = network.createCheckpoint();
        const training = compileTraining(network, regressionObjective);
        expect(() => network.probeObjectiveLandscape([[1, 0]], [[0]], training))
            .toThrow(NonFiniteNumericalError);
        expect(network.createCheckpoint()).toEqual(before);
    });

    it('rejects an incompatible mutated objective before evaluation, trace, or landscape evidence', () => {
        const network = makeNetwork();
        const training = compileTraining(network, regressionObjective);
        (training.objective.spec as { dataLoss: { kind: string } }).dataLoss.kind =
            'binary-cross-entropy-with-logits';

        expect(() => network.evaluateDataLoss([[1]], [[0]], training.objective)).toThrow(RangeError);
        expect(() => network.evaluateObjective([[1]], [[0]], training.objective)).toThrow(RangeError);
        expect(() => network.tracePredictionV2([1], [0], training.objective)).toThrow(RangeError);
        expect(() => network.probeObjectiveLandscape(
            [[1], [2]],
            [[0], [1]],
            training,
        )).toThrow(RangeError);
        expect(() => network.explainBackpropStepV2([[1]], [[0]], training)).toThrow(RangeError);
    });

    it('matches an equivalent V2 dry-run and preserves every live training-state surface', () => {
        const network = makeNetwork({ inputSize: 2 });
        network.setWeight(0, 0, 0, 0.5);
        network.setWeight(0, 0, 1, -0.25);
        network.setBias(0, 0, 0.1);
        const objectiveSpec: ObjectiveSpecV2 = {
            dataLoss: { kind: 'mean-squared-error' },
            penalty: { kind: 'l2', coefficient: 0.2, applyTo: 'weights' },
            reduction: 'mean-per-sample',
        };
        const training = compileTraining(network, objectiveSpec, {
            learningRate: 0.05,
            optimizer: { kind: 'adam', beta1: 0.9, beta2: 0.999, epsilon: 1e-8 },
            gradientClipping: {
                kind: 'global-norm',
                maximumNorm: 0.25,
                scope: 'total-objective-gradient',
            },
        });
        network.trainBatchV2([[1, 0]], [[0]], training);
        network.setBias(0, 0, network.getBias(0, 0) + 0.01);
        const inputs = [[1, 2], [-1, 0.5]];
        const targets = [[1], [-0.5]];
        const before = {
            checkpoint: network.createCheckpoint(),
            weights: network.getWeights(),
            biases: network.getBiases(),
            weightGrads: network.getWeightGrads(),
            biasGrads: network.getBiasGrads(),
            step: network.getStep(),
            revision: network.getRevision(),
            recentGradient: network.getRecentGradientSnapshot(),
        };
        const expectedDryRun = new Network(network.config);
        expectedDryRun.restoreCheckpoint(before.checkpoint);
        const expected = expectedDryRun.trainBatchV2(inputs, targets, training);

        const explanation = network.explainBackpropStepV2(inputs, targets, training);

        expect(explanation.objective).toEqual(expected.objective);
        expect(explanation.gradients).toEqual(expected.gradients);
        expect(explanation.batchSize).toBe(inputs.length);
        expect(explanation.layers).toHaveLength(1);
        expect(explanation.layers[0].meanAbsErrorSignal).toBeGreaterThan(0);
        expect(explanation.layers[0].meanAbsUpdate).toBeGreaterThan(0);
        expect(network.createCheckpoint()).toEqual(before.checkpoint);
        expect(network.getWeights()).toEqual(before.weights);
        expect(network.getBiases()).toEqual(before.biases);
        expect(network.getWeightGrads()).toEqual(before.weightGrads);
        expect(network.getBiasGrads()).toEqual(before.biasGrads);
        expect(network.getStep()).toBe(before.step);
        expect(network.getRevision()).toBe(before.revision);
        expect(network.getRecentGradientSnapshot()).toEqual(before.recentGradient);
    });
});
