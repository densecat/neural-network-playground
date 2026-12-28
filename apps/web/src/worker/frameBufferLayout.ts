export function flattenWeights(
    weights: number[][][],
): { buffer: Float32Array; layerSizes: number[] } {
    if (weights.length === 0) {
        return {
            buffer: new Float32Array(0),
            layerSizes: [],
        };
    }

    let totalWeights = 0;
    const layerSizes = [weights[0][0]?.length ?? 0];

    for (const layer of weights) {
        layerSizes.push(layer.length);
        for (const neuron of layer) {
            totalWeights += neuron.length;
        }
    }

    const buffer = new Float32Array(totalWeights);
    let offset = 0;
    for (const layer of weights) {
        for (const neuron of layer) {
            buffer.set(neuron, offset);
            offset += neuron.length;
        }
    }

    return { buffer, layerSizes };
}

export function flattenBiases(biases: number[][]): Float32Array {
    let totalBiases = 0;
    for (const layer of biases) {
        totalBiases += layer.length;
    }

    const buffer = new Float32Array(totalBiases);
    let offset = 0;
    for (const layer of biases) {
        buffer.set(layer, offset);
        offset += layer.length;
    }

    return buffer;
}

export function flattenNeuronGrids(
    neuronGrids: number[][] | Float32Array[],
    gridSize: number,
): { buffer: Float32Array; layout: { count: number; gridSize: number } } {
    const count = neuronGrids.length;
    const buffer = new Float32Array(count * gridSize * gridSize);

    for (let i = 0; i < count; i++) {
        buffer.set(neuronGrids[i], i * gridSize * gridSize);
    }

    return {
        buffer,
        layout: { count, gridSize },
    };
}

/**
 * Helper: Reconstruct nested weight arrays from a flat Float32Array + layout.
 * Returns weights[layer][neuron][prevNeuron].
 */
export function unflattenWeights(
    flat: Float32Array,
    layerSizes: number[],
): number[][][] {
    const weights: number[][][] = [];
    let offset = 0;
    for (let l = 0; l < layerSizes.length - 1; l++) {
        const fanIn = layerSizes[l];
        const fanOut = layerSizes[l + 1];
        const layer: number[][] = [];
        for (let n = 0; n < fanOut; n++) {
            const neuronWeights: number[] = [];
            for (let w = 0; w < fanIn; w++) {
                neuronWeights.push(flat[offset++]);
            }
            layer.push(neuronWeights);
        }
        weights.push(layer);
    }
    return weights;
}

/**
 * Helper: Reconstruct nested bias arrays from a flat Float32Array + layout.
 * Returns biases[layer][neuron].
 */
export function unflattenBiases(
    flat: Float32Array,
    layerSizes: number[],
): number[][] {
    const biases: number[][] = [];
    let offset = 0;
    for (let l = 1; l < layerSizes.length; l++) {
        const layerBiases: number[] = [];
        for (let n = 0; n < layerSizes[l]; n++) {
            layerBiases.push(flat[offset++]);
        }
        biases.push(layerBiases);
    }
    return biases;
}

/**
 * Helper: Extract a single neuron's grid from the flattened neuronGrids buffer.
 * Neuron grids are stored as: neuronGrids[neuronIndex * gridLength .. (neuronIndex+1) * gridLength].
 */
export function extractNeuronGrid(
    neuronGrids: Float32Array,
    neuronIndex: number,
    gridLength: number,
): Float32Array {
    const start = neuronIndex * gridLength;
    return neuronGrids.subarray(start, start + gridLength);
}

// ── Flat-buffer offset helpers ─────────────────────────────────────────────
// `layerSizes` is [inputSize, h1, ..., outputSize]. Layer index `l` refers
// to the weight matrix mapping layer l → layer l+1 (so l ranges over
// 0..layerSizes.length-2). These helpers let UI components read the packed
// weight / bias Float32Arrays emitted by the worker without unflattening
// into nested number[][][] arrays on every frame.

/** Start offset (in weights buffer) of the weight row for a given layer. */
export function layerWeightOffset(layerSizes: number[], layerIdx: number): number {
    let offset = 0;
    for (let l = 0; l < layerIdx; l++) {
        offset += layerSizes[l] * layerSizes[l + 1];
    }
    return offset;
}

/** Start offset (in biases buffer) of the bias row for a given layer. */
export function layerBiasOffset(layerSizes: number[], layerIdx: number): number {
    let offset = 0;
    for (let l = 1; l <= layerIdx; l++) {
        offset += layerSizes[l];
    }
    return offset;
}
