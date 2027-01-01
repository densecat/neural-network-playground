import type { DatasetId } from '@nn-playground/engine';

/** Every dataset with its short name, in the order the pickers show them. */
export const DATASETS: [DatasetId, string][] = [
    ['circle', 'Circle'],
    ['xor', 'XOR'],
    ['gauss', 'Gaussian'],
    ['spiral', 'Spiral'],
    ['moons', 'Moons'],
    ['checkerboard', 'Checker'],
    ['rings', 'Rings'],
    ['heart', 'Heart'],
    ['three-class-clusters', 'Three-Class'],
    ['reg-plane', 'Plane'],
    ['reg-gauss', 'Multi-Gauss']];
