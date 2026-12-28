import type {
    ExperimentRunRecordV2,
    StandardExperimentRecipeV2,
} from '@nn-playground/shared';

const DATASET_LABELS: Readonly<Record<StandardExperimentRecipeV2['task']['dataset'], string>> = {
    circle: 'Circle',
    xor: 'XOR',
    gauss: 'Gaussian',
    spiral: 'Spiral',
    moons: 'Moons',
    checkerboard: 'Checkerboard',
    rings: 'Rings',
    heart: 'Heart',
    'three-class-clusters': 'Three-class clusters',
    'reg-plane': 'Regression plane',
    'reg-gauss': 'Regression gaussian',
};

const OPTIMIZER_LABELS: Readonly<Record<StandardExperimentRecipeV2['training']['optimizer']['kind'], string>> = {
    sgd: 'SGD',
    'sgd-momentum': 'SGD + momentum',
    adam: 'Adam',
};

export function createDefaultRunTitle(
    recipe: StandardExperimentRecipeV2,
    snapshot: ExperimentRunRecordV2['snapshot'],
): string {
    const outputWidth = recipe.task.kind === 'multiclass-classification' ? 3 : 1;
    const architecture = [
        recipe.inputs.featureIds.length,
        ...recipe.model.hiddenLayers,
        outputWidth,
    ].join('-');
    const optimizer = OPTIMIZER_LABELS[recipe.training.optimizer.kind];
    return `${DATASET_LABELS[recipe.task.dataset]} · ${architecture} · ${optimizer} · step ${snapshot.model.step}`;
}
