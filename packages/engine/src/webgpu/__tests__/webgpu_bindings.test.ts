import { describe, expect, it, vi } from 'vitest';
import { WebGPUGridPredictor } from '../predictGridGPU.js';
import { GPUBufferUsage, type GPUBuffer, type GPUDevice } from '../types.js';

// Exercise the actual WGSL source, bind group, and uploads in the constructor.
// This recorder does not compile shaders or claim hardware execution.
function recordPipeline() {
    const buffers: (GPUBuffer & { usage: number })[] = [];
    const uploads = new Map<GPUBuffer, ArrayBufferView | ArrayBuffer>();
    const resources = new Map<number, GPUBuffer>();
    const storage: number[] = [];
    let shader = '';
    const device: GPUDevice = {
        queue: {
            writeBuffer(buffer, _, data) { uploads.set(buffer, data); },
            submit: vi.fn(),
            onSubmittedWorkDone: vi.fn(),
        },
        createBuffer({ size, usage }) {
            const buffer = {
                size, usage, destroy: vi.fn(), mapAsync: vi.fn(), getMappedRange: vi.fn(), unmap: vi.fn(),
            };
            buffers.push(buffer);
            return buffer;
        },
        createBindGroupLayout({ entries }) {
            for (const entry of entries) {
                if (entry.buffer?.type !== 'uniform') storage.push(entry.binding);
            }
            return {};
        },
        createBindGroup({ entries }) {
            for (const entry of entries) resources.set(entry.binding, entry.resource.buffer);
            return {};
        },
        createShaderModule({ code }) { shader = code; return {}; },
        createPipelineLayout: () => ({}),
        createComputePipeline: () => ({}),
        createCommandEncoder() { throw new Error('Constructor should not dispatch'); },
    };
    return { device, buffers, uploads, resources, storage, shader: () => shader };
}

describe('WebGPU grid bindings', () => {
    it.each([
        [2, 1],
        [2, 3, 2, 1],
        [9, 16, 16, 16, 16, 16, 16, 1],
    ].map(layerSizes => ({ layerSizes })))('shares offsets for $layerSizes', ({ layerSizes }) => {
        const recorder = recordPipeline();
        const { buffers, device, uploads, resources, storage } = recorder;
        const predictor = new WebGPUGridPredictor({
            device, layerSizes, gridLen: 7, hiddenActivation: 'tanh', outputActivation: 'sigmoid',
        });
        const shaderStorage = [...recorder.shader().matchAll(/@binding\((\d+)\)\s*var<storage/g)]
            .map(match => Number(match[1]));
        expect(storage).toEqual([0, 1, 2, 3, 4, 6, 7, 8]);
        expect(shaderStorage).toEqual(storage);
        expect([...resources.keys()]).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8]);
        const unitOffsets = uploads.get(resources.get(8)!) as Uint32Array;
        expect(unitOffsets).toBeInstanceOf(Uint32Array);
        let neurons = 0;
        for (let l = 0; l < layerSizes.length - 1; l++) {
            expect(unitOffsets[l]).toBe(neurons);
            neurons += layerSizes[l + 1];
        }
        expect(resources.get(1)?.size).toBe(neurons * 4);
        expect(resources.get(4)?.size).toBe(neurons * 4 * 7);
        expect(uploads.size).toBe(3);
        expect(buffers.filter(b => b.usage & GPUBufferUsage.STORAGE))
            .toHaveLength(8);
        predictor.dispose();
        for (const buffer of buffers) expect(buffer.destroy).toHaveBeenCalledOnce();
    });

    it('rejects unsupported softmax before allocating resources', () => {
        const { buffers, device } = recordPipeline();
        expect(() => new WebGPUGridPredictor({
            device, layerSizes: [2, 3], gridLen: 7, hiddenActivation: 'relu', outputActivation: 'softmax',
        })).toThrow(/softmax/);
        expect(buffers).toHaveLength(0);
    });
});
