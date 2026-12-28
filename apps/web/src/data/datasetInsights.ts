import type { DatasetType } from '@nn-playground/engine';

export function getDatasetTopologyHint(dataset: DatasetType, hiddenLayers: readonly number[]): string | null {
    if (dataset === 'xor' && hiddenLayers.length === 0) {
        return 'XOR is not linearly separable, so add a hidden layer before training.';
    }
    if (dataset === 'gauss' && hiddenLayers.length >= 2) {
        return 'Gaussian blobs are usually simple enough that this much depth can obscure the linear story.';
    }
    if (
        ['spiral', 'moons', 'checkerboard', 'rings', 'heart', 'three-class-clusters', 'reg-gauss'].includes(dataset) &&
        hiddenLayers.length === 0
    ) {
        return 'This dataset usually needs hidden layers to bend the model beyond a straight boundary.';
    }
    return null;
}
