// ── Shared constants ──
import type { FeatureFlags, NetworkConfig, TrainingConfig, DataConfig } from '@nn-playground/engine';
import { validateExperimentDocument } from './experimentSchema.js';
import type { ExperimentDocumentV2, StandardExperimentRecipeV2 } from './types.js';

export const DEFAULT_SEED = 42;
export const DEFAULT_NUM_SAMPLES = 300;
export const GRID_SIZE = 40; // heatmap resolution (40×40 = 1600 predictions)

export const MAX_HIDDEN_LAYERS = 6;
export const MAX_NEURONS_PER_LAYER = 16;

export const DEFAULT_FEATURES: FeatureFlags = {
    x: true, y: true,
    xSquared: false, ySquared: false,
    xy: false,
    sinX: false, sinY: false,
    cosX: false, cosY: false,
};

export const DEFAULT_NETWORK: Omit<NetworkConfig, 'inputSize'> = {
    hiddenLayers: [4, 4],
    outputSize: 1,
    activation: 'tanh',
    outputActivation: 'sigmoid',
    weightInit: 'xavier',
    seed: DEFAULT_SEED,
};

export const DEFAULT_TRAINING: TrainingConfig = {
    learningRate: 0.03,
    batchSize: 10,
    lossType: 'crossEntropy',
    optimizer: 'sgd',
    momentum: 0.9,
    regularization: 'none',
    regularizationRate: 0,
    gradientClip: null,
};

export const DEFAULT_DATA: DataConfig = {
    dataset: 'circle',
    problemType: 'classification',
    trainTestRatio: 0.5,
    noise: 0,
    numSamples: DEFAULT_NUM_SAMPLES,
    seed: DEFAULT_SEED,
};

const DEFAULT_EXPERIMENT_DOCUMENT_CANDIDATE = {
    kind: 'nn-playground-experiment',
    schemaVersion: 2,
    recipe: {
        data: {
            sampleCount: DEFAULT_NUM_SAMPLES,
            trainFraction: 0.5,
            noise: 0,
            seed: DEFAULT_SEED,
        },
        inputs: {
            featureIds: ['x', 'y'],
        },
        model: {
            hiddenLayers: [4, 4],
            hiddenActivation: 'tanh',
            initialization: 'xavier',
            seed: DEFAULT_SEED,
        },
        training: {
            batchSize: 10,
            learningRate: 0.03,
            schedule: { kind: 'constant' },
            optimizer: { kind: 'sgd' },
            gradientClipping: { kind: 'none' },
        },
        task: {
            kind: 'binary-classification',
            dataset: 'circle',
        },
        objective: {
            dataLoss: { kind: 'binary-cross-entropy-with-logits' },
            penalty: { kind: 'none' },
            reduction: 'mean-per-sample',
        },
    },
    view: {
        showTestData: false,
        discretizeOutput: false,
    },
} as const satisfies ExperimentDocumentV2;

const defaultExperimentValidation = validateExperimentDocument(
    DEFAULT_EXPERIMENT_DOCUMENT_CANDIDATE,
);
if (!defaultExperimentValidation.ok) {
    const details = defaultExperimentValidation.issues
        .map((issue) => `${issue.code} at ${issue.path}: ${issue.message}`)
        .join('; ');
    throw new Error(`Invalid built-in DEFAULT_EXPERIMENT_DOCUMENT: ${details}`);
}

export const DEFAULT_EXPERIMENT_DOCUMENT = defaultExperimentValidation.value;

export const FIRST_RUN_EXERCISE_RECIPE = {
    data: { sampleCount: 80, trainFraction: 0.5, noise: 0, seed: 42 },
    inputs: { featureIds: ['x', 'y'] },
    model: { hiddenLayers: [], hiddenActivation: 'tanh', initialization: 'zeros', seed: 42 },
    training: {
        batchSize: 40,
        learningRate: 3,
        schedule: { kind: 'constant' },
        optimizer: { kind: 'sgd' },
        gradientClipping: { kind: 'none' },
    },
    task: { kind: 'binary-classification', dataset: 'gauss' },
    objective: {
        dataLoss: { kind: 'binary-cross-entropy-with-logits' },
        penalty: { kind: 'none' },
        reduction: 'mean-per-sample',
    },
} as const satisfies StandardExperimentRecipeV2;
