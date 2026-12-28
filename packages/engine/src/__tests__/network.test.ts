import { describe, it, expect, vi } from 'vitest';
import { Network, buildGridInputs } from '../network.js';
import { compileObjective } from '../index.js';
import { getActiveFeatures, defaultFeatureFlags } from '../features.js';
import { categoricalCrossEntropy } from '../losses.js';
import { NonFiniteNumericalError } from '../numericalError.js';
import type { CompiledTrainingContractV2, NetworkConfig, TrainingConfig } from '../types.js';

function makeConfig(overrides: Partial<NetworkConfig> = {}): NetworkConfig {
    return {
        inputSize: 2,
        hiddenLayers: [4],
        outputSize: 1,
        activation: 'tanh',
        outputActivation: 'sigmoid',
        weightInit: 'xavier',
        seed: 42,
        ...overrides,
    };
}

const defaultTraining: TrainingConfig = {
    learningRate: 0.03,
    batchSize: 10,
    lossType: 'crossEntropy',
    optimizer: 'sgd',
    momentum: 0.9,
    regularization: 'none',
    regularizationRate: 0,
    gradientClip: null,
};

function compileTraining(
    network: Network,
    overrides: Partial<Omit<CompiledTrainingContractV2, 'objective'>> = {},
): CompiledTrainingContractV2 {
    const dataLoss = network.config.outputActivation === 'linear'
        ? { kind: 'mean-squared-error' as const }
        : { kind: 'binary-cross-entropy-with-logits' as const };
    return {
        learningRate: 0.03,
        batchSize: 10,
        schedule: { kind: 'constant' },
        optimizer: { kind: 'sgd' },
        gradientClipping: { kind: 'none' },
        objective: compileObjective(
            { dataLoss, penalty: { kind: 'none' }, reduction: 'mean-per-sample' },
            network.config,
        ),
        ...overrides,
    };
}

function makeSoftmaxConfig(overrides: Partial<NetworkConfig> = {}): NetworkConfig {
    return makeConfig({
        hiddenLayers: [],
        outputSize: 3,
        outputActivation: 'softmax' as unknown as NetworkConfig['outputActivation'],
        ...overrides,
    });
}

function makeCategoricalTraining(overrides: Partial<TrainingConfig> = {}): TrainingConfig {
    return {
        ...defaultTraining,
        lossType: 'categoricalCrossEntropy' as unknown as TrainingConfig['lossType'],
        optimizer: 'sgd',
        momentum: 0,
        regularization: 'none',
        regularizationRate: 0,
        gradientClip: null,
        ...overrides,
    };
}

function captureNonFinite(action: () => unknown): NonFiniteNumericalError {
    try {
        action();
    } catch (error) {
        expect(error).toBeInstanceOf(NonFiniteNumericalError);
        return error as NonFiniteNumericalError;
    }
    throw new Error('expected a NonFiniteNumericalError');
}

describe('Network construction', () => {
    it('creates a network with correct layer sizes', () => {
        const net = new Network(makeConfig());
        const weights = net.getWeights();
        const biases = net.getBiases();

        // 2 → [4] → 1: two weight matrices
        expect(weights).toHaveLength(2);
        // First layer: 4 neurons, each with 2 weights
        expect(weights[0]).toHaveLength(4);
        expect(weights[0][0]).toHaveLength(2);
        // Output layer: 1 neuron, 4 weights
        expect(weights[1]).toHaveLength(1);
        expect(weights[1][0]).toHaveLength(4);

        // Biases: 2 layers
        expect(biases).toHaveLength(2);
        expect(biases[0]).toHaveLength(4);
        expect(biases[1]).toHaveLength(1);
    });

    it('creates a deeper network correctly', () => {
        const net = new Network(makeConfig({ hiddenLayers: [8, 6, 4] }));
        const w = net.getWeights();
        // Layers: 2→8, 8→6, 6→4, 4→1 = 4 weight matrices
        expect(w).toHaveLength(4);
        expect(w[0]).toHaveLength(8);
        expect(w[1]).toHaveLength(6);
        expect(w[2]).toHaveLength(4);
        expect(w[3]).toHaveLength(1);
    });

    it('is deterministic with same seed', () => {
        const a = new Network(makeConfig());
        const b = new Network(makeConfig());
        expect(a.getWeights()).toEqual(b.getWeights());
        expect(a.getBiases()).toEqual(b.getBiases());
    });

    it('different seeds produce different weights', () => {
        const a = new Network(makeConfig({ seed: 1 }));
        const b = new Network(makeConfig({ seed: 2 }));
        expect(a.getWeights()).not.toEqual(b.getWeights());
    });

    it('rejects non-finite or non-positive layer sizes', () => {
        expect(() => new Network(makeConfig({ inputSize: 0 }))).toThrow(RangeError);
        expect(() => new Network(makeConfig({ outputSize: Number.POSITIVE_INFINITY }))).toThrow(RangeError);
        expect(() => new Network(makeConfig({ hiddenLayers: [4, -1] }))).toThrow(RangeError);
        expect(() => new Network(makeConfig({ hiddenLayers: [4, 1.5] }))).toThrow(RangeError);
    });
});

describe('Network forward pass', () => {
    it('produces output of correct shape', () => {
        const net = new Network(makeConfig());
        const out = net.forward([0.5, -0.3]);
        expect(out).toHaveLength(1);
    });

    it('output is in [0, 1] for sigmoid output', () => {
        const net = new Network(makeConfig());
        for (let i = 0; i < 20; i++) {
            const x = Math.random() * 2 - 1;
            const y = Math.random() * 2 - 1;
            const out = net.forward([x, y]);
            expect(out[0]).toBeGreaterThanOrEqual(0);
            expect(out[0]).toBeLessThanOrEqual(1);
        }
    });

    it('forward pass is deterministic', () => {
        const net = new Network(makeConfig());
        const a = net.forward([0.5, -0.3]);
        const b = net.forward([0.5, -0.3]);
        expect(a).toEqual(b);
    });

    it('linear output activation can produce values outside [0,1]', () => {
        const net = new Network(makeConfig({ outputActivation: 'linear' }));
        // With xavier-init weights, some inputs may produce values outside [0,1]
        for (let i = 0; i < 50; i++) {
            net.forward([i * 0.1 - 2.5, i * 0.1 - 2.5]);
        }
        // May or may not be outside range, but output should be a valid number
        const out = net.forward([1, 1]);
        expect(isNaN(out[0])).toBe(false);
    });

    it('softplus output remains finite for saturated positive inputs', () => {
        const net = new Network(makeConfig({
            inputSize: 1,
            hiddenLayers: [],
            outputSize: 1,
            outputActivation: 'softplus',
            weightInit: 'zeros',
        }));
        net.setWeight(0, 0, 0, 1000);

        const out = net.forward([1]);

        expect(Number.isFinite(out[0])).toBe(true);
        expect(out[0]).toBeCloseTo(1000, 8);
    });
});

describe('Network training', () => {
    it('loss decreases when training on a simple pattern', () => {
        const net = new Network(makeConfig());
        const inputs = [
            [0, 0], [0, 1], [1, 0], [1, 1],
        ];
        // XOR labels
        const targets = [[0], [1], [1], [0]];

        // Measure initial loss
        const metrics0 = net.evaluate(inputs, targets, 'crossEntropy', 'classification');

        // Train for many steps
        for (let epoch = 0; epoch < 200; epoch++) {
            net.trainBatch(inputs, targets, defaultTraining);
        }

        const metrics1 = net.evaluate(inputs, targets, 'crossEntropy', 'classification');
        expect(metrics1.loss).toBeLessThan(metrics0.loss);
    });

    it('trainBatch returns a loss value', () => {
        const net = new Network(makeConfig());
        const loss = net.trainBatch([[0, 0], [1, 1]], [[0], [1]], defaultTraining);
        expect(typeof loss).toBe('number');
        expect(isNaN(loss)).toBe(false);
        expect(loss).toBeGreaterThanOrEqual(0);
    });

    it('rejects invalid learning-rate schedules before applying a batch update', () => {
        const net = new Network(makeConfig());

        expect(() => net.trainBatch(
            [[0, 0], [1, 1]],
            [[0], [1]],
            { ...defaultTraining, lrSchedule: { type: 'step', stepSize: 0, gamma: 0.5 } as any },
        )).toThrow(RangeError);

        expect(() => net.trainBatch(
            [[0, 0], [1, 1]],
            [[0], [1]],
            { ...defaultTraining, lrSchedule: { type: 'cosine', totalSteps: 10, minLr: -1 } as any },
        )).toThrow(RangeError);
    });

    it('trains past cosine anneal completion when the schedule decays to lr = 0', () => {
        const net = new Network(makeConfig());
        const training: TrainingConfig = {
            ...defaultTraining,
            lrSchedule: { type: 'cosine', totalSteps: 3, minLr: 0 },
        };

        for (let i = 0; i < 6; i++) {
            expect(() => net.trainBatch([[0, 0], [1, 1]], [[0], [1]], training)).not.toThrow();
        }

        // Weights stay pinned once the annealed lr holds at zero.
        const frozen = net.getWeights();
        net.trainBatch([[0, 0], [1, 1]], [[0], [1]], training);
        expect(net.getWeights()).toEqual(frozen);
    });

    it('preserves recent gradient magnitudes for layer stats after a batch update', () => {
        const net = new Network(makeConfig());

        net.trainBatch([[0, 0], [1, 1]], [[0], [1]], defaultTraining);

        const stats = net.getLayerStats();
        expect(stats).toHaveLength(2);
        expect(stats.some((layer) => layer.meanAbsGradient > 0)).toBe(true);
    });
});

describe('Network evaluate', () => {
    it('returns loss and accuracy for classification', () => {
        const net = new Network(makeConfig());
        const metrics = net.evaluate(
            [[0, 0], [1, 1]],
            [[0], [1]],
            'crossEntropy',
            'classification',
        );
        expect(typeof metrics.loss).toBe('number');
        expect(metrics.accuracy).toBeDefined();
        expect(metrics.accuracy!).toBeGreaterThanOrEqual(0);
        expect(metrics.accuracy!).toBeLessThanOrEqual(1);
    });

    it('returns correct confusion matrix for classification', () => {
        const net = new Network(makeConfig({ inputSize: 1 }));
        // Mock forward pass to precisely control the prediction class
        // If input[0] > 0 -> return 0.9 (Class 1)
        // If input[0] <= 0 -> return 0.1 (Class 0)
        vi.spyOn(net, 'forward').mockImplementation((input: number[]) => {
            return input[0] > 0 ? [0.9] : [0.1];
        });

        const inputs = [[1], [-1], [1], [-1]];
        const targets = [[1], [1], [0], [0]];

        // Sample 0: input [1] -> pred 1, target 1 -> True Positive (TP)
        // Sample 1: input [-1] -> pred 0, target 1 -> False Negative (FN)
        // Sample 2: input [1] -> pred 1, target 0 -> False Positive (FP)
        // Sample 3: input [-1] -> pred 0, target 0 -> True Negative (TN)

        const metrics = net.evaluate(inputs, targets, 'crossEntropy', 'classification');

        expect(metrics.confusionMatrix).toEqual({ tp: 1, fn: 1, fp: 1, tn: 1 });
        expect((metrics as any).multiclassConfusionMatrix).toBeUndefined();
        expect(metrics.accuracy).toBe(0.5); // 2 correct out of 4
    });

    it('keeps evaluation metrics finite and equivalent to public forward predictions', () => {
        const config = makeConfig({ outputSize: 2, outputActivation: 'sigmoid' });
        const net = new Network(config);
        const inputs = [[0, 0], [1, 1], [0.25, 0.75]];
        const targets = [[1, 0], [0, 1], [0, 1]];
        const lossFn = (prediction: number, target: number): number => {
            const eps = 1e-12;
            const p = Math.min(Math.max(prediction, eps), 1 - eps);
            return -(target * Math.log(p) + (1 - target) * Math.log(1 - p));
        };
        let expectedLoss = 0;
        let expectedCorrect = 0;

        for (let i = 0; i < inputs.length; i++) {
            const pred = net.forward(inputs[i]);
            for (let o = 0; o < pred.length; o++) {
                expect(Number.isFinite(pred[o])).toBe(true);
                expectedLoss += lossFn(pred[o], targets[i][o]);
            }
            const predClass = pred[1] > pred[0] ? 1 : 0;
            const targetClass = targets[i][1] > targets[i][0] ? 1 : 0;
            if (predClass === targetClass) expectedCorrect++;
        }

        const metrics = net.evaluate(inputs, targets, 'crossEntropy', 'classification');

        expect(Number.isFinite(metrics.loss)).toBe(true);
        expect(metrics.loss).toBeCloseTo(expectedLoss / (inputs.length * config.outputSize), 12);
        expect(metrics.accuracy).toBe(expectedCorrect / inputs.length);
    });

    it('returns loss without accuracy for regression', () => {
        const net = new Network(makeConfig({ outputActivation: 'linear' }));
        const metrics = net.evaluate(
            [[0, 0], [1, 1]],
            [[0.5], [1.5]],
            'mse',
            'regression',
        );
        expect(typeof metrics.loss).toBe('number');
        expect(metrics.accuracy).toBeUndefined();
        expect(metrics.confusionMatrix).toBeUndefined();
        expect((metrics as any).multiclassConfusionMatrix).toBeUndefined();
    });
});

describe('Network private multiclass softmax foundation', () => {
    it('produces normalized softmax outputs without exposing a shared config value', () => {
        const net = new Network(makeSoftmaxConfig());
        const out = net.forward([0.75, -0.25]);

        expect(out).toHaveLength(3);
        expect(out.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 12);
        for (const value of out) {
            expect(value).toBeGreaterThan(0);
            expect(value).toBeLessThan(1);
            expect(Number.isFinite(value)).toBe(true);
        }
    });

    it('trains categorical cross-entropy by increasing the target-class probability', () => {
        const net = new Network(makeSoftmaxConfig({ weightInit: 'zeros' }));
        const input = [0, 0];
        const target = [0, 1, 0];
        const before = net.forward(input);
        const loss = net.trainBatch([input], [target], makeCategoricalTraining({ learningRate: 0.3 }));
        const after = net.forward(input);

        expect(loss).toBeCloseTo(-Math.log(1 / 3), 10);
        expect(after[1]).toBeGreaterThan(before[1]);
        expect(after[0]).toBeLessThan(before[0]);
        expect(after[2]).toBeLessThan(before[2]);
    });

    it('matches finite-difference gradients for softmax plus categorical cross-entropy', () => {
        const net = new Network(makeSoftmaxConfig({ seed: 9 }));
        const input = [0.4, -0.2];
        const target = [0.2, 0.3, 0.5];
        const lossType = 'categoricalCrossEntropy' as unknown as TrainingConfig['lossType'];

        net.forward(input);
        net.backward(target, lossType);
        const analyticWeightGrads = net.getWeightGrads();
        const analyticBiasGrads = net.getBiasGrads();
        const weights = net.getWeights();
        const biases = net.getBiases();
        const eps = 1e-5;

        for (let n = 0; n < weights[0].length; n++) {
            for (let w = 0; w < weights[0][n].length; w++) {
                const original = weights[0][n][w];
                net.setWeight(0, n, w, original + eps);
                const lossPlus = categoricalCrossEntropy(net.forward(input), target);
                net.setWeight(0, n, w, original - eps);
                const lossMinus = categoricalCrossEntropy(net.forward(input), target);
                net.setWeight(0, n, w, original);

                const numerical = (lossPlus - lossMinus) / (2 * eps);
                expect(analyticWeightGrads[0][n][w]).toBeCloseTo(numerical, 4);
            }
        }

        for (let n = 0; n < biases[0].length; n++) {
            const original = biases[0][n];
            net.setBias(0, n, original + eps);
            const lossPlus = categoricalCrossEntropy(net.forward(input), target);
            net.setBias(0, n, original - eps);
            const lossMinus = categoricalCrossEntropy(net.forward(input), target);
            net.setBias(0, n, original);

            const numerical = (lossPlus - lossMinus) / (2 * eps);
            expect(analyticBiasGrads[0][n]).toBeCloseTo(numerical, 4);
        }
    });

    it('matches finite-difference gradients through a hidden layer', () => {
        const net = new Network(makeSoftmaxConfig({
            hiddenLayers: [3],
            activation: 'tanh',
            seed: 13,
        }));
        const input = [0.25, -0.4];
        const target = [0.1, 0.2, 0.7];
        const lossType = 'categoricalCrossEntropy' as unknown as TrainingConfig['lossType'];

        net.forward(input);
        net.backward(target, lossType);
        const analyticWeightGrads = net.getWeightGrads();
        const analyticBiasGrads = net.getBiasGrads();
        const weights = net.getWeights();
        const biases = net.getBiases();
        const eps = 1e-5;

        for (let l = 0; l < weights.length; l++) {
            for (let n = 0; n < weights[l].length; n++) {
                for (let w = 0; w < weights[l][n].length; w++) {
                    const original = weights[l][n][w];
                    net.setWeight(l, n, w, original + eps);
                    const lossPlus = categoricalCrossEntropy(net.forward(input), target);
                    net.setWeight(l, n, w, original - eps);
                    const lossMinus = categoricalCrossEntropy(net.forward(input), target);
                    net.setWeight(l, n, w, original);

                    const numerical = (lossPlus - lossMinus) / (2 * eps);
                    expect(analyticWeightGrads[l][n][w]).toBeCloseTo(numerical, 4);
                }
            }
        }

        for (let l = 0; l < biases.length; l++) {
            for (let n = 0; n < biases[l].length; n++) {
                const original = biases[l][n];
                net.setBias(l, n, original + eps);
                const lossPlus = categoricalCrossEntropy(net.forward(input), target);
                net.setBias(l, n, original - eps);
                const lossMinus = categoricalCrossEntropy(net.forward(input), target);
                net.setBias(l, n, original);

                const numerical = (lossPlus - lossMinus) / (2 * eps);
                expect(analyticBiasGrads[l][n]).toBeCloseTo(numerical, 4);
            }
        }
    });

    it('evaluates multiclass accuracy and mean categorical loss per sample', () => {
        const net = new Network(makeSoftmaxConfig({ weightInit: 'zeros' }));
        net.setBias(0, 0, 2);
        net.setBias(0, 1, 0);
        net.setBias(0, 2, -1);

        const inputs = [[0, 0], [1, 1]];
        const targets = [[1, 0, 0], [0, 1, 0]];
        const prediction = net.forward(inputs[0]);
        const expectedLoss = (
            categoricalCrossEntropy(prediction, targets[0]) +
            categoricalCrossEntropy(prediction, targets[1])
        ) / 2;
        const metrics = net.evaluate(
            inputs,
            targets,
            'categoricalCrossEntropy' as unknown as TrainingConfig['lossType'],
            'classification',
        );

        expect(metrics.loss).toBeCloseTo(expectedLoss, 12);
        expect(metrics.accuracy).toBe(0.5);
        expect(metrics.confusionMatrix).toBeUndefined();
    });

    it.each([1e300, -1e300])('retains categorical loss at equal logits of %s', (offset) => {
        const net = new Network(makeSoftmaxConfig({ weightInit: 'zeros' }));
        for (let neuron = 0; neuron < 3; neuron++) net.setBias(0, neuron, offset);

        const metrics = net.evaluate(
            [[0, 0], [1, 1]],
            [[1, 0, 0], [0.2, 0.3, 0.5]],
            'categoricalCrossEntropy',
            'classification',
        );

        expect(metrics.loss).toBeCloseTo(Math.log(3), 12);
    });

    it('returns a bounded 3x3 multiclass confusion matrix distinct from the binary field', () => {
        const net = new Network(makeSoftmaxConfig({ inputSize: 1 }));
        vi.spyOn(net, 'forward').mockImplementation((input: number[]) => {
            switch (input[0]) {
                case 0:
                    return [0.8, 0.1, 0.1];
                case 1:
                    return [0.1, 0.2, 0.7];
                case 2:
                    return [0.1, 0.1, 0.8];
                case 3:
                    return [0.1, 0.6, 0.3];
                default:
                    return [0.2, 0.7, 0.1];
            }
        });

        const metrics = net.evaluate(
            [[0], [1], [2], [3], [4]],
            [
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [0, 0, 1],
                [0, 1, 0],
            ],
            'categoricalCrossEntropy' as unknown as TrainingConfig['lossType'],
            'classification',
        );

        expect(metrics.confusionMatrix).toBeUndefined();
        expect((metrics as any).multiclassConfusionMatrix).toEqual({
            classCount: 3,
            classLabels: [0, 1, 2],
            counts: [
                1, 0, 0,
                0, 1, 1,
                0, 1, 1,
            ],
        });
        expect((metrics as any).multiclassConfusionMatrix.counts.reduce(
            (sum: number, value: number) => sum + value,
            0,
        )).toBe(5);
        expect(metrics.accuracy).toBe(0.6);
    });

    it('does not attach a 3x3 metric for multiclass-like non-softmax evaluation', () => {
        const net = new Network(makeConfig({
            inputSize: 1,
            hiddenLayers: [],
            outputSize: 3,
            outputActivation: 'sigmoid',
        }));
        vi.spyOn(net, 'forward').mockReturnValue([0.8, 0.1, 0.1]);

        const metrics = net.evaluate(
            [[0]],
            [[1, 0, 0]],
            'crossEntropy',
            'classification',
        );

        expect(metrics.confusionMatrix).toBeUndefined();
        expect((metrics as any).multiclassConfusionMatrix).toBeUndefined();
    });

    it('rejects categorical cross-entropy without softmax output', () => {
        const net = new Network(makeConfig({ outputSize: 3, outputActivation: 'sigmoid' }));
        expect(() => net.trainBatch(
            [[0, 0]],
            [[1, 0, 0]],
            makeCategoricalTraining(),
        )).toThrow(RangeError);
    });

    it('rejects categorical targets that are not normalized distributions', () => {
        const net = new Network(makeSoftmaxConfig());
        expect(() => net.evaluate(
            [[0, 0]],
            [[1, 1, 0]],
            'categoricalCrossEntropy' as unknown as TrainingConfig['lossType'],
            'classification',
        )).toThrow(RangeError);
    });

    it('reports a non-finite categorical target sum', () => {
        const net = new Network(makeSoftmaxConfig({ weightInit: 'zeros' }));
        const error = captureNonFinite(() => net.evaluate(
            [[0, 0]],
            [[Number.MAX_VALUE, Number.MAX_VALUE, 0]],
            'categoricalCrossEntropy',
            'classification',
        ));

        expect(error).toMatchObject({ path: 'target.sum', value: Infinity });
    });

    it('rejects softmax output with non-categorical losses', () => {
        const net = new Network(makeSoftmaxConfig());
        expect(() => net.trainBatch(
            [[0, 0]],
            [[1, 0, 0]],
            { ...defaultTraining, lossType: 'mse' },
        )).toThrow(RangeError);
    });
});

describe('Network gradient clipping (global-norm)', () => {
    it('clipping a very small norm produces no change vs no clipping', () => {
        const cfg = makeConfig();
        const a = new Network(cfg);
        const b = new Network(cfg);
        const noClip: TrainingConfig = { ...defaultTraining, gradientClip: null };
        const largeClip: TrainingConfig = { ...defaultTraining, gradientClip: 100 };
        a.trainBatch([[0, 0], [1, 1]], [[0], [1]], noClip);
        b.trainBatch([[0, 0], [1, 1]], [[0], [1]], largeClip);
        expect(JSON.stringify(a.getWeights())).toBe(JSON.stringify(b.getWeights()));
    });

    it('very tight clip produces different weights than no clip', () => {
        const cfg = makeConfig();
        const a = new Network(cfg);
        const b = new Network(cfg);
        const noClip: TrainingConfig = { ...defaultTraining, gradientClip: null };
        const tightClip: TrainingConfig = { ...defaultTraining, gradientClip: 0.01 };
        // Train for a few iterations so the clip actually fires.
        for (let i = 0; i < 5; i++) {
            a.trainBatch([[0, 0], [1, 1]], [[0], [1]], noClip);
            b.trainBatch([[0, 0], [1, 1]], [[0], [1]], tightClip);
        }
        expect(JSON.stringify(a.getWeights())).not.toBe(JSON.stringify(b.getWeights()));
    });
});

describe('Network optimizer routing (biases)', () => {
    it('biases change when training with Adam', () => {
        const net = new Network(makeConfig());
        const initialBiases = JSON.stringify(net.getBiases());
        const adamTraining: TrainingConfig = { ...defaultTraining, optimizer: 'adam' };

        for (let i = 0; i < 5; i++) {
            net.trainBatch([[0, 0], [1, 1]], [[0], [1]], adamTraining);
        }
        expect(JSON.stringify(net.getBiases())).not.toBe(initialBiases);
    });

    it('training.momentum is honoured by sgdMomentum', () => {
        // Train two identical networks, one with momentum 0.9 and one with
        // momentum 0.0 — they must produce different weights.
        const config = makeConfig();
        const netA = new Network(config);
        const netB = new Network(config);

        const momentumHigh: TrainingConfig = { ...defaultTraining, optimizer: 'sgdMomentum', momentum: 0.9 };
        const momentumZero: TrainingConfig = { ...defaultTraining, optimizer: 'sgdMomentum', momentum: 0.0 };

        for (let i = 0; i < 20; i++) {
            netA.trainBatch([[0, 0], [1, 1]], [[0], [1]], momentumHigh);
            netB.trainBatch([[0, 0], [1, 1]], [[0], [1]], momentumZero);
        }
        expect(JSON.stringify(netA.getWeights())).not.toBe(JSON.stringify(netB.getWeights()));
    });
});

describe('Network reset', () => {
    it('resets weights to initial state with same seed', () => {
        const config = makeConfig();
        const net = new Network(config);
        const initialWeights = JSON.stringify(net.getWeights());

        // Train a bit
        net.trainBatch([[0, 0], [1, 1]], [[0], [1]], defaultTraining);
        const trainedWeights = JSON.stringify(net.getWeights());
        expect(trainedWeights).not.toBe(initialWeights);

        // Reset
        net.reset();
        const resetWeights = JSON.stringify(net.getWeights());
        expect(resetWeights).toBe(initialWeights);
    });

    it('resets step counter to 0', () => {
        const net = new Network(makeConfig());
        net.trainBatch([[0, 0]], [[0]], defaultTraining);
        expect(net.getStep()).toBeGreaterThan(0);
        net.reset();
        expect(net.getStep()).toBe(0);
    });
});

describe('Network serialize/deserialize', () => {
    it('round-trips through serialize/deserialize', () => {
        const net = new Network(makeConfig());
        // Train a bit to change weights
        net.trainBatch([[0, 0], [1, 1]], [[0], [1]], defaultTraining);

        const data = net.serialize();
        const restored = Network.deserialize(data);

        expect(restored.getWeights()).toEqual(net.getWeights());
        expect(restored.getBiases()).toEqual(net.getBiases());
    });

    it('deserialized network produces same output', () => {
        const net = new Network(makeConfig());
        net.trainBatch([[0.5, -0.3]], [[1]], defaultTraining);

        const restored = Network.deserialize(net.serialize());
        const input = [0.2, 0.8];
        expect(restored.forward(input)).toEqual(net.forward(input));
    });

    it('rejects invalid serialized dimensions', () => {
        const data = new Network(makeConfig()).serialize();

        expect(() => Network.deserialize({
            ...data,
            config: { ...data.config, inputSize: 0 },
        })).toThrow(RangeError);
        expect(() => Network.deserialize({
            ...data,
            weights: data.weights.slice(0, -1),
        })).toThrow(RangeError);
        expect(() => Network.deserialize({
            ...data,
            biases: data.biases.slice(0, -1),
        })).toThrow(RangeError);
    });

    it('rejects serialized weights with missing rows or wrong row sizes', () => {
        const data = new Network(makeConfig()).serialize();
        const missingRow = {
            ...data,
            weights: data.weights.map((layer) => layer.map((row) => [...row])),
        };
        missingRow.weights[0] = missingRow.weights[0].slice(0, -1);

        const wrongRowSize = {
            ...data,
            weights: data.weights.map((layer) => layer.map((row) => [...row])),
        };
        wrongRowSize.weights[0][0] = wrongRowSize.weights[0][0].slice(0, -1);

        expect(() => Network.deserialize(missingRow)).toThrow(RangeError);
        expect(() => Network.deserialize(wrongRowSize)).toThrow(RangeError);
    });

    it('rejects serialized biases with wrong sizes', () => {
        const data = new Network(makeConfig()).serialize();
        const wrongBiasSize = {
            ...data,
            biases: data.biases.map((layer) => [...layer]),
        };
        wrongBiasSize.biases[0] = wrongBiasSize.biases[0].slice(0, -1);

        expect(() => Network.deserialize(wrongBiasSize)).toThrow(RangeError);
    });

    it('rejects non-finite serialized parameter values', () => {
        const badWeight = new Network(makeConfig()).serialize();
        badWeight.weights[0][0][0] = Number.NaN;

        const badBias = new Network(makeConfig()).serialize();
        badBias.biases[0][0] = Number.POSITIVE_INFINITY;

        expect(() => Network.deserialize(badWeight)).toThrow(RangeError);
        expect(() => Network.deserialize(badBias)).toThrow(RangeError);
    });
});

describe('Network checkpoints', () => {
    it('restores Adam optimizer state so resumed training matches uninterrupted training', () => {
        const config = makeConfig();
        const adamTraining: TrainingConfig = { ...defaultTraining, optimizer: 'adam' };
        const inputs = [[0, 0], [1, 1], [0, 1], [1, 0]];
        const targets = [[0], [1], [1], [0]];

        const continuous = new Network(config);
        for (let i = 0; i < 5; i++) {
            continuous.trainBatch(inputs, targets, adamTraining);
        }
        const checkpoint = continuous.createCheckpoint();
        for (let i = 0; i < 4; i++) {
            continuous.trainBatch(inputs, targets, adamTraining);
        }

        const restored = new Network(config);
        restored.trainBatch(inputs, targets, { ...adamTraining, learningRate: 0.5 });
        restored.restoreCheckpoint(checkpoint);
        for (let i = 0; i < 4; i++) {
            restored.trainBatch(inputs, targets, adamTraining);
        }

        expect(restored.getStep()).toBe(continuous.getStep());
        expect(restored.getWeights()).toEqual(continuous.getWeights());
        expect(restored.getBiases()).toEqual(continuous.getBiases());
        expect(restored.forward([0.25, 0.75])).toEqual(continuous.forward([0.25, 0.75]));
    });
});

describe('Network snapshot', () => {
    it('returns a well-formed snapshot', () => {
        const net = new Network(makeConfig());
        const snap = net.getSnapshot(
            0, 0,
            { loss: 0.5, accuracy: 0.6 },
            { loss: 0.55, accuracy: 0.55 },
            [0.5, 0.5, 0.5, 0.5],
            2,
        );
        expect(snap.step).toBe(0);
        expect(snap.epoch).toBe(0);
        expect(snap.trainMetrics.loss).toBe(0.5);
        expect(snap.testMetrics.loss).toBe(0.55);
        expect(snap.weights).toBeDefined();
        expect(snap.biases).toBeDefined();
        expect(snap.outputGrid).toEqual([0.5, 0.5, 0.5, 0.5]);
        expect(snap.gridSize).toBe(2);
    });

    it('snapshot weights are copies (not references)', () => {
        const net = new Network(makeConfig());
        const snap = net.getSnapshot(0, 0, { loss: 0 }, { loss: 0 }, [], 0);
        // Mutating snapshot should not affect network
        snap.weights[0][0][0] = 99999;
        expect(net.getWeights()[0][0][0]).not.toBe(99999);
    });
});

describe('buildGridInputs', () => {
    it('produces gridSize² inputs', () => {
        const active = getActiveFeatures(defaultFeatureFlags());
        const inputs = buildGridInputs(20, active);
        expect(inputs).toHaveLength(400); // 20*20
    });

    it('each input has correct feature dimension', () => {
        const active = getActiveFeatures(defaultFeatureFlags());
        const inputs = buildGridInputs(5, active);
        for (const inp of inputs) {
            expect(inp).toHaveLength(2); // x and y features
        }
    });

    it('rejects grid sizes smaller than 2', () => {
        const active = getActiveFeatures(defaultFeatureFlags());
        expect(() => buildGridInputs(1, active)).toThrow(RangeError);
    });

    it('rejects non-integer grid sizes', () => {
        const active = getActiveFeatures(defaultFeatureFlags());
        expect(() => buildGridInputs(2.5, active)).toThrow(RangeError);
    });
});

describe('predictGridInto', () => {
    it('writes identical results to predictGrid', () => {
        const net = new Network(makeConfig());
        const active = getActiveFeatures(defaultFeatureFlags());
        const gridInputs = buildGridInputs(10, active);

        const expected = net.predictGrid(gridInputs);
        const target = new Float32Array(gridInputs.length);
        net.predictGridInto(gridInputs, target);

        for (let i = 0; i < expected.length; i++) {
            expect(target[i]).toBeCloseTo(expected[i], 5);
        }
    });
});

describe('predictMulticlassBoundaryInto', () => {
    it('writes deterministic class indexes and winning confidences for softmax outputs', () => {
        const net = new Network(makeSoftmaxConfig({ hiddenLayers: [3], seed: 12 }));
        const gridInputs = [
            [-1, -1],
            [0, 0],
            [1, 1],
            [1, -1],
        ];
        const classTarget = new Uint8Array(gridInputs.length);
        const confidenceTarget = new Float32Array(gridInputs.length);

        net.predictMulticlassBoundaryInto(gridInputs, classTarget, confidenceTarget);

        for (let i = 0; i < gridInputs.length; i++) {
            const output = net.forward(gridInputs[i]);
            let expectedClass = 0;
            for (let classIndex = 1; classIndex < output.length; classIndex++) {
                if (output[classIndex] > output[expectedClass]) {
                    expectedClass = classIndex;
                }
            }

            expect(classTarget[i]).toBe(expectedClass);
            expect(classTarget[i]).toBeGreaterThanOrEqual(0);
            expect(classTarget[i]).toBeLessThan(3);
            expect(confidenceTarget[i]).toBeCloseTo(output[expectedClass], 6);
            expect(confidenceTarget[i]).toBeGreaterThanOrEqual(0);
            expect(confidenceTarget[i]).toBeLessThanOrEqual(1);
        }
    });

    it('rejects scalar networks and mismatched target lengths', () => {
        const scalar = new Network(makeConfig());
        const multiclass = new Network(makeSoftmaxConfig());
        const gridInputs = [[0, 0], [1, 1]];

        expect(() => scalar.predictMulticlassBoundaryInto(
            gridInputs,
            new Uint8Array(2),
            new Float32Array(2),
        )).toThrow(RangeError);

        expect(() => multiclass.predictMulticlassBoundaryInto(
            gridInputs,
            new Uint8Array(1),
            new Float32Array(2),
        )).toThrow(RangeError);

        expect(() => multiclass.predictMulticlassBoundaryInto(
            gridInputs,
            new Uint8Array(2),
            new Float32Array(1),
        )).toThrow(RangeError);
    });
});

describe('predictGridWithNeuronsInto', () => {
    it('writes exact Float32 output and flattened neuron-grid bytes', () => {
        const net = new Network(makeConfig({ hiddenLayers: [3, 2] }));
        const active = getActiveFeatures(defaultFeatureFlags());
        const gridInputs = buildGridInputs(5, active);
        const gridLen = gridInputs.length;
        const { outputGrid, neuronGrids } = net.predictGridWithNeurons(gridInputs);
        const totalNeurons = net.getTotalNeuronCount();
        const outputTarget = new Float32Array(gridLen);
        const neuronTarget = new Float32Array(totalNeurons * gridLen);
        const expectedNeuronTarget = new Float32Array(totalNeurons * gridLen);
        for (let neuronIndex = 0; neuronIndex < neuronGrids.length; neuronIndex++) {
            expectedNeuronTarget.set(neuronGrids[neuronIndex], neuronIndex * gridLen);
        }

        net.predictGridWithNeuronsInto(gridInputs, outputTarget, neuronTarget);

        expect(outputTarget).toEqual(outputGrid);
        expect(neuronTarget).toEqual(expectedNeuronTarget);
        expect(new Uint8Array(outputTarget.buffer)).toEqual(new Uint8Array(outputGrid.buffer));
        expect(new Uint8Array(neuronTarget.buffer)).toEqual(
            new Uint8Array(expectedNeuronTarget.buffer),
        );
    });

    it.each([
        ['Float32 output and Float32 neurons', Float32Array, Float32Array],
        ['Float64 output and Float64 neurons', Float64Array, Float64Array],
        ['Float32 output and Float64 neurons', Float32Array, Float64Array],
        ['Float64 output and Float32 neurons', Float64Array, Float32Array],
    ] as const)('preserves target precision with %s', (_label, OutputArray, NeuronArray) => {
        const net = new Network(makeConfig({
            inputSize: 1,
            hiddenLayers: [],
            outputSize: 1,
            activation: 'linear',
            outputActivation: 'linear',
            weightInit: 'zeros',
        }));
        net.setWeight(0, 0, 0, Math.SQRT2);
        net.setBias(0, 0, 1 / 3);
        const gridInputs = [[0.25], [-0.5]];
        const exactValues = gridInputs.map(([input]) => Math.SQRT2 * input + 1 / 3);
        const outputTarget = new OutputArray(gridInputs.length);
        const neuronTarget = new NeuronArray(gridInputs.length);

        net.predictGridWithNeuronsInto(gridInputs, outputTarget, neuronTarget);

        const expectedOutput = exactValues.map((value) => (
            outputTarget instanceof Float32Array ? Math.fround(value) : value
        ));
        const expectedNeurons = exactValues.map((value) => (
            neuronTarget instanceof Float32Array ? Math.fround(value) : value
        ));
        expect(Array.from(outputTarget)).toEqual(expectedOutput);
        expect(Array.from(neuronTarget)).toEqual(expectedNeurons);
    });

    it('rejects an undersized output target before writing either target', () => {
        const net = new Network(makeConfig({ hiddenLayers: [3, 2] }));
        const gridInputs = [[0, 0], [1, 1]];
        const outputTarget = new Float64Array([123.5]);
        const neuronTarget = new Float64Array(net.getTotalNeuronCount() * gridInputs.length);
        neuronTarget.fill(456.5);
        const outputBefore = outputTarget.slice();
        const neuronsBefore = neuronTarget.slice();

        expect(() => net.predictGridWithNeuronsInto(
            gridInputs,
            outputTarget,
            neuronTarget,
        )).toThrow(RangeError);

        expect(outputTarget).toEqual(outputBefore);
        expect(neuronTarget).toEqual(neuronsBefore);
    });

    it('rejects an undersized neuron target before writing either target', () => {
        const net = new Network(makeConfig({ hiddenLayers: [3, 2] }));
        const gridInputs = [[0, 0], [1, 1]];
        const outputTarget = new Float64Array(gridInputs.length);
        outputTarget.fill(123.5);
        const neuronTarget = new Float64Array(
            net.getTotalNeuronCount() * gridInputs.length - 1,
        );
        neuronTarget.fill(456.5);
        const outputBefore = outputTarget.slice();
        const neuronsBefore = neuronTarget.slice();

        expect(() => net.predictGridWithNeuronsInto(
            gridInputs,
            outputTarget,
            neuronTarget,
        )).toThrow(RangeError);

        expect(outputTarget).toEqual(outputBefore);
        expect(neuronTarget).toEqual(neuronsBefore);
    });

    it('reports exact Float32 overflow paths and converted values', () => {
        const net = new Network(makeConfig({
            inputSize: 1,
            hiddenLayers: [],
            outputSize: 1,
            activation: 'linear',
            outputActivation: 'linear',
            weightInit: 'zeros',
        }));
        net.setWeight(0, 0, 0, 1e100);

        const outputError = captureNonFinite(() => net.predictGridWithNeuronsInto(
            [[1]],
            new Float32Array(1),
            new Float64Array(1),
        ));
        const neuronError = captureNonFinite(() => net.predictGridWithNeuronsInto(
            [[1]],
            new Float64Array(1),
            new Float32Array(1),
        ));

        expect(outputError).toMatchObject({
            path: 'predictionGrid.output[0]',
            value: Number.POSITIVE_INFINITY,
        });
        expect(neuronError).toMatchObject({
            path: 'predictionGrid.neurons[0][0]',
            value: Number.POSITIVE_INFINITY,
        });
    });
});

describe('getWeightsFlat / getBiasesFlat', () => {
    it('flat weights contain all values from nested weights', () => {
        const net = new Network(makeConfig({ hiddenLayers: [4, 3] }));
        const nested = net.getWeights();
        const { buffer, layerSizes } = net.getWeightsFlat();

        expect(layerSizes).toEqual([2, 4, 3, 1]);

        // Count expected total
        let expectedTotal = 0;
        for (const layer of nested) {
            for (const neuron of layer) {
                expectedTotal += neuron.length;
            }
        }
        expect(buffer.length).toBe(expectedTotal);

        // Verify values match
        let idx = 0;
        for (const layer of nested) {
            for (const neuron of layer) {
                for (const w of neuron) {
                    expect(buffer[idx]).toBeCloseTo(w, 5);
                    idx++;
                }
            }
        }
    });

    it('flat biases contain all values from nested biases', () => {
        const net = new Network(makeConfig({ hiddenLayers: [4, 3] }));
        const nested = net.getBiases();
        const flat = net.getBiasesFlat();

        let expectedTotal = 0;
        for (const layer of nested) {
            expectedTotal += layer.length;
        }
        expect(flat.length).toBe(expectedTotal);

        let idx = 0;
        for (const layer of nested) {
            for (const b of layer) {
                expect(flat[idx]).toBeCloseTo(b, 5);
                idx++;
            }
        }
    });
});

describe('getTotalNeuronCount', () => {
    it('returns correct total for single hidden layer', () => {
        const net = new Network(makeConfig({ hiddenLayers: [4] }));
        // 4 hidden + 1 output = 5
        expect(net.getTotalNeuronCount()).toBe(5);
    });

    it('returns correct total for multi-layer network', () => {
        const net = new Network(makeConfig({ hiddenLayers: [8, 6, 4] }));
        // 8 + 6 + 4 + 1 = 19
        expect(net.getTotalNeuronCount()).toBe(19);
    });
});

describe('prediction tracing', () => {
    it('returns a pure-copy trace whose output matches forward', () => {
        const net = new Network(makeConfig({ hiddenLayers: [3, 2] }));
        const input = [0.25, -0.5];
        const trace = net.tracePredictionV2(input, [1], compileTraining(net).objective);

        expect(trace.input).toEqual(input);
        expect(trace.output).toEqual(net.forward(input));
        expect(trace.target).toEqual([1]);
        expect(trace.sampleDataLoss).toBeGreaterThan(0);
        expect(trace.layers.map((layer) => layer.activations.length)).toEqual([3, 2, 1]);
        expect(trace.layers.map((layer) => layer.preActivations.length)).toEqual([3, 2, 1]);

        trace.layers[0].activations[0] = 999;
        const nextTrace = net.tracePredictionV2(input, [1], compileTraining(net).objective);
        expect(nextTrace.layers[0].activations[0]).not.toBe(999);
    });

    it('rejects invalid trace inputs and target shapes', () => {
        const net = new Network(makeConfig());
        const { objective } = compileTraining(net);

        expect(() => net.tracePredictionV2([1], [1], objective)).toThrow(RangeError);
        expect(() => net.tracePredictionV2([1, 2], [1, 0], objective)).toThrow(RangeError);
    });
});

describe('backprop explanation', () => {
    it('returns bounded deterministic layer summaries without mutating the live network', () => {
        const net = new Network(makeConfig({ hiddenLayers: [3, 2] }));
        const training = compileTraining(net, { learningRate: 0.05 });
        const inputs = [[0, 0], [1, 1], [0.5, -0.25]];
        const targets = [[0], [1], [1]];
        net.trainBatchV2(inputs, targets, training);

        const beforeCheckpoint = net.createCheckpoint();
        const beforeSnapshot = net.getSnapshot(12, 1, { loss: 0.4 }, { loss: 0.5 }, [0], 1);
        const beforeStats = net.getLayerStats();

        const explanation = net.explainBackpropStepV2(inputs, targets, training);
        const again = net.explainBackpropStepV2(inputs, targets, training);

        expect(explanation).toEqual(again);
        expect(explanation.layers).toHaveLength(3);
        expect(explanation.batchSize).toBe(inputs.length);
        expect(explanation.objective.dataLoss).toBeGreaterThanOrEqual(0);
        expect(explanation.gradients.totalGradientNorm).toBeGreaterThan(0);
        expect(explanation.gradients.clipScale).toBe(1);
        expect(explanation.summary).toContain('healthy');

        for (const layer of explanation.layers) {
            expect(layer.meanAbsErrorSignal).toBeGreaterThanOrEqual(0);
            expect(layer.maxAbsErrorSignal).toBeGreaterThanOrEqual(layer.meanAbsErrorSignal);
            expect(layer.meanAbsGradient).toBeGreaterThanOrEqual(0);
            expect(layer.maxAbsGradient).toBeGreaterThanOrEqual(layer.meanAbsGradient);
            expect(layer.meanAbsUpdate).toBeGreaterThanOrEqual(0);
            expect(layer.maxAbsUpdate).toBeGreaterThanOrEqual(layer.meanAbsUpdate);
            expect(['tiny', 'healthy', 'large', 'clipped']).toContain(layer.status);
            expect(layer.note.length).toBeGreaterThan(0);
        }

        expect(net.createCheckpoint()).toEqual(beforeCheckpoint);
        expect(net.getSnapshot(12, 1, { loss: 0.4 }, { loss: 0.5 }, [0], 1)).toEqual(beforeSnapshot);
        expect(net.getLayerStats()).toEqual(beforeStats);
    });

    it('includes bias-only gradients and updates in layer summaries', () => {
        const net = new Network(makeConfig({ hiddenLayers: [], outputActivation: 'linear' }));
        const explanation = net.explainBackpropStepV2([[0, 0], [0, 0]], [[2], [-1]], compileTraining(net, { learningRate: 0.1 }));

        expect(explanation.layers).toHaveLength(1);
        expect(explanation.layers[0].meanAbsGradient).toBeGreaterThan(0);
        expect(explanation.layers[0].meanAbsUpdate).toBeGreaterThan(0);
    });

    it('summarizes activations and error signals across the full batch independent of sample order', () => {
        const net = new Network(makeConfig({ hiddenLayers: [3], outputActivation: 'linear' }));
        const training = compileTraining(net, { learningRate: 0.02 });
        const inputs = [[-1, 0.5], [0.25, -0.75], [1, 1]];
        const targets = [[-0.25], [0.75], [1.25]];

        const forward = net.explainBackpropStepV2(inputs, targets, training);
        const reversed = net.explainBackpropStepV2([...inputs].reverse(), [...targets].reverse(), training);

        for (let l = 0; l < forward.layers.length; l++) {
            expect(forward.layers[l].meanAbsErrorSignal).toBeCloseTo(reversed.layers[l].meanAbsErrorSignal, 12);
            expect(forward.layers[l].maxAbsErrorSignal).toBeCloseTo(reversed.layers[l].maxAbsErrorSignal, 12);
            expect(forward.layers[l].meanActivation).toBeCloseTo(reversed.layers[l].meanActivation, 12);
            expect(forward.layers[l].activationStd).toBeCloseTo(reversed.layers[l].activationStd, 12);
        }
    });

    it('reports global clipping as a scalar clip scale instead of per-parameter clipping', () => {
        const net = new Network(makeConfig({ hiddenLayers: [4], outputActivation: 'linear' }));
        const inputs = [[10, -10], [-10, 10], [8, 8]];
        const targets = [[10], [-10], [12]];
        const unclipped = net.explainBackpropStepV2(inputs, targets, compileTraining(net, { learningRate: 0.5 }));
        const clipped = net.explainBackpropStepV2(inputs, targets, compileTraining(net, {
            learningRate: 0.5,
            gradientClipping: { kind: 'global-norm', maximumNorm: 0.001, scope: 'total-objective-gradient' },
        }));

        expect(unclipped.gradients.clipScale).toBe(1);
        expect(clipped.gradients.clipScale).toBeGreaterThan(0);
        expect(clipped.gradients.clipScale).toBeLessThan(1);
        expect(clipped.summary).toContain('clipped');
        expect(clipped.layers.some((layer) => layer.status === 'clipped')).toBe(true);
    });

    it('rejects invalid backprop explanation batches', () => {
        const net = new Network(makeConfig());
        const training = compileTraining(net);

        expect(() => net.explainBackpropStepV2([], [], training)).toThrow(RangeError);
        expect(() => net.explainBackpropStepV2([[1]], [[1]], training)).toThrow(RangeError);
        expect(() => net.explainBackpropStepV2([[1, 2]], [[1, 0]], training)).toThrow(RangeError);
    });
});

describe('objective landscape probe', () => {
    const probeInputs = [
        [0, 0],
        [1, 1],
        [0, 1],
        [1, 0],
        [0.25, 0.75],
        [0.75, 0.25],
    ];
    const probeTargets = [[0], [1], [1], [0], [1], [1]];

    it('returns deterministic bounded objective grid metadata', () => {
        const net = new Network(makeConfig({ hiddenLayers: [3] }));
        net.trainBatchV2(probeInputs, probeTargets, compileTraining(net));

        const probe = net.probeObjectiveLandscape(probeInputs, probeTargets, compileTraining(net), {
            gridSize: 7,
            maxSamples: 4,
            radius: 0.1,
        });
        const again = net.probeObjectiveLandscape(probeInputs, probeTargets, compileTraining(net), {
            gridSize: 7,
            maxSamples: 4,
            radius: 0.1,
        });

        expect(probe).toEqual(again);
        expect(probe.gridSize).toBe(7);
        expect(probe.sampleCount).toBe(4);
        expect(probe.objectives).toHaveLength(49);
        expect(probe.axisA.parameter.kind).toBe('weight');
        expect(probe.axisB.parameter.kind).toBe('weight');
        expect(probe.axisA.parameter).not.toEqual(probe.axisB.parameter);
        expect(probe.axisA.offsets).toHaveLength(7);
        expect(probe.axisB.offsets).toHaveLength(7);
        expect(probe.centerObjective).toBeCloseTo(probe.objectives[3 * 7 + 3], 6);
        expect(probe.minObjective).toBeCloseTo(Math.min(...probe.objectives), 6);
        expect(probe.maxObjective).toBeCloseTo(Math.max(...probe.objectives), 6);
        expect(probe.best.row).toBeGreaterThanOrEqual(0);
        expect(probe.best.row).toBeLessThan(7);
        expect(probe.best.col).toBeGreaterThanOrEqual(0);
        expect(probe.best.col).toBeLessThan(7);
        expect(probe.summary).toContain('Training-objective');

        for (const objective of probe.objectives) {
            expect(Number.isFinite(objective)).toBe(true);
            expect(objective).toBeGreaterThanOrEqual(0);
        }
    });

    it('does not mutate live weights, biases, optimizer state, or step count', () => {
        const net = new Network(makeConfig({ hiddenLayers: [3] }));
        const training = compileTraining(net, { optimizer: { kind: 'adam', beta1: 0.9, beta2: 0.999, epsilon: 1e-8 } });
        for (let i = 0; i < 3; i++) {
            net.trainBatchV2(probeInputs, probeTargets, training);
        }
        const before = net.createCheckpoint();

        net.probeObjectiveLandscape(probeInputs, probeTargets, training, {
            gridSize: 5,
            maxSamples: 6,
            radius: 0.05,
        });

        expect(net.createCheckpoint()).toEqual(before);
    });

    it('rejects invalid loss landscape probe bounds and batches', () => {
        const net = new Network(makeConfig({ hiddenLayers: [3] }));
        const training = compileTraining(net);

        expect(() => net.probeObjectiveLandscape([], [], training)).toThrow(RangeError);
        expect(() => net.probeObjectiveLandscape([[0, 0]], [[1]], training, { gridSize: 8 })).toThrow(RangeError);
        expect(() => net.probeObjectiveLandscape([[0, 0]], [[1]], training, { gridSize: 1 })).toThrow(RangeError);
        expect(() => net.probeObjectiveLandscape([[0, 0]], [[1]], training, { maxSamples: 65 })).toThrow(RangeError);
        expect(() => net.probeObjectiveLandscape([[0, 0]], [[1]], training, { radius: 0 })).toThrow(RangeError);
        expect(() => net.probeObjectiveLandscape([[0, 0]], [[1]], training, { radius: 1.01 })).toThrow(RangeError);
        expect(() => (
            new Network(makeConfig({ inputSize: 1, hiddenLayers: [], outputSize: 1 }))
                .probeObjectiveLandscape([[0]], [[1]], training)
        )).toThrow(RangeError);
    });
});
