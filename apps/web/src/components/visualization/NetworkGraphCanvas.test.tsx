import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { StrictMode } from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import {
    NetworkGraphCanvas,
    classifyNeuronActivity,
    computeChangedEdgeKeys,
} from './NetworkGraphCanvas.tsx';
import {
    resetFrameBuffer,
    updateFrameBuffer,
    getFrameVersions,
} from '../../worker/frameBuffer.ts';
import { useTrainingStore } from '../../store/useTrainingStore.ts';
import { useLayoutStore } from '../../store/useLayoutStore.ts';
import { PREPARED_PRESETS } from '@nn-playground/shared';
import {
    installPreparedForTest,
    updateCompiledForTest,
} from '../../test/playgroundStoreTestUtils.ts';
import {
    edgeFilterOptions,
    hitTestEdge,
    hitTestNode,
    paintEdges,
    paintNodes,
    shouldRenderEdge,
} from './networkGraphPainter.ts';

const BASE_PREPARED = PREPARED_PRESETS.find((entry) => entry.id === 'single-neuron')!.prepared;
const MULTICLASS_PREPARED = PREPARED_PRESETS.find(
    (entry) => entry.id === 'three-class-clusters',
)!.prepared;

// Minimal Canvas2D mock — just enough for paintEdges/paintNodes
// to run. We assert at the integration level that the component mounts and
// triggers a paint; the painter helpers are exercised in isolation below.
function createMockContext() {
    return {
        clearRect: vi.fn(),
        fillRect: vi.fn(),
        beginPath: vi.fn(),
        moveTo: vi.fn(),
        lineTo: vi.fn(),
        bezierCurveTo: vi.fn(),
        arc: vi.fn(),
        fill: vi.fn(),
        stroke: vi.fn(),
        fillText: vi.fn(),
        setTransform: vi.fn(),
        translate: vi.fn(),
        scale: vi.fn(),
        save: vi.fn(),
        restore: vi.fn(),
        createImageData: (w: number, h: number) => ({
            width: w,
            height: h,
            data: new Uint8ClampedArray(w * h * 4),
        }),
        putImageData: vi.fn(),
        drawImage: vi.fn(),
        setLineDash: vi.fn(),
        imageSmoothingEnabled: false,
        imageSmoothingQuality: 'low' as const,
        fillStyle: '',
        strokeStyle: '',
        lineWidth: 1,
        font: '',
        textAlign: 'start' as CanvasTextAlign,
        textBaseline: 'alphabetic' as CanvasTextBaseline,
    };
}

describe('NetworkGraphCanvas', () => {
    const originalGetContext = HTMLCanvasElement.prototype.getContext;
    const originalResizeObserver = window.ResizeObserver;

    beforeEach(() => {
        resetFrameBuffer();
        useTrainingStore.setState({
            frameVersion: 0,
            layerStatsVersion: 0,
            trainPoints: [],
            testPoints: [],
            pendingConfigSource: null,
            networkConfigLoading: false,
        });
        useLayoutStore.setState({
            activeLessonId: null,
            activeLessonStepIndex: null,
            graphView: 'weights',
            edgeFilter: 'all',
        });
        installPreparedForTest(BASE_PREPARED);
        updateCompiledForTest((compiled) => ({
            ...compiled,
            data: { ...compiled.data, dataset: 'gauss' },
            network: { ...compiled.network, hiddenLayers: [], activation: 'tanh' },
            features: {
                x: true,
                y: true,
                xSquared: false,
                ySquared: false,
                xy: false,
                sinX: false,
                sinY: false,
                cosX: false,
                cosY: false,
            },
        }));

        HTMLCanvasElement.prototype.getContext = vi.fn(
            () => createMockContext() as unknown as CanvasRenderingContext2D,
        ) as unknown as typeof HTMLCanvasElement.prototype.getContext;

        class ResizeObserverMock {
            observe() {}
            disconnect() {}
        }
        Object.defineProperty(window, 'ResizeObserver', {
            configurable: true,
            value: ResizeObserverMock,
        });
    });

    afterEach(() => {
        HTMLCanvasElement.prototype.getContext = originalGetContext;
        Object.defineProperty(window, 'ResizeObserver', {
            configurable: true,
            value: originalResizeObserver,
        });
    });

    it('mounts and paints when the frame buffer carries weights', () => {
        // 2-input → 2-hidden → 1-output network with one weight slot per edge.
        const layerSizes = [2, 2, 1];
        const weights = new Float32Array([0.3, -0.5, 0.7, -0.2, 0.9, -0.4]);
        const biases = new Float32Array([0.1, -0.1, 0.05]);

        act(() => {
            updateFrameBuffer({
                weights,
                biases,
                weightLayout: { layerSizes },
            });
            useTrainingStore.setState({ frameVersion: getFrameVersions().frameVersion });
        });

        // Match the network shape the component reads from the store.
        updateCompiledForTest((compiled) => ({
            ...compiled,
            network: { ...compiled.network, hiddenLayers: [2] },
        }));

        const { container } = render(<NetworkGraphCanvas />);
        const canvas = container.querySelector('canvas');
        expect(canvas).not.toBeNull();
    });

    it('exposes a screen-reader summary describing the network shape', () => {
        updateCompiledForTest((compiled) => ({
            ...compiled,
            network: { ...compiled.network, hiddenLayers: [4, 4], activation: 'tanh' },
        }));
        const { container } = render(<NetworkGraphCanvas />);
        const desc = container.querySelector('#network-graph-desc');
        expect(desc).not.toBeNull();
        expect(desc!.textContent).toContain('hidden layer');
        expect(desc!.textContent).toContain('Hidden activation: tanh');
    });

    it('names the graph while retaining its dynamic network description', () => {
        updateCompiledForTest((compiled) => ({
            ...compiled,
            network: { ...compiled.network, hiddenLayers: [4, 4], activation: 'tanh' },
        }));

        render(<NetworkGraphCanvas />);

        const graph = screen.getByRole('img', { name: 'Neural network graph' });
        expect(graph).toHaveAccessibleDescription(/Neural network:/);
        expect(graph).toHaveAttribute('aria-describedby', 'network-graph-desc');
    });

    it('describes approved multiclass output shapes without scalar copy', () => {
        installPreparedForTest(MULTICLASS_PREPARED);
        updateCompiledForTest((compiled) => ({
            ...compiled,
            network: { ...compiled.network, hiddenLayers: [4, 4], activation: 'tanh' },
        }));

        const { container } = render(<NetworkGraphCanvas />);

        expect(container.querySelector('#network-graph-desc')).toHaveTextContent(
            '3 outputs. Hidden activation: tanh. Output activation: softmax.',
        );
    });

    it('clears any active tooltip when the pointer leaves the canvas', () => {
        const { container } = render(<NetworkGraphCanvas />);
        const canvas = container.querySelector('canvas')!;
        // Synthetic pointermove well inside the canvas — won't intersect
        // anything in our default container layout, but we still exercise
        // the handler's no-op branch.
        fireEvent.pointerMove(canvas, { clientX: 10, clientY: 10 });
        fireEvent.pointerLeave(canvas);
        expect(container.querySelector('.network-tooltip')).toBeNull();
    });

    it('keeps a hovered weight current while the pointer stays still', () => {
        updateCompiledForTest((compiled) => ({ ...compiled, network: { ...compiled.network, hiddenLayers: [2] } }));
        const publish = (weight: number) => {
            updateFrameBuffer({
                weights: new Float32Array(6).fill(weight),
                biases: new Float32Array(3),
                weightLayout: { layerSizes: [2, 2, 1] },
            });
            useTrainingStore.setState(getFrameVersions());
        };
        act(() => publish(0.5));
        const { container } = render(<NetworkGraphCanvas />);
        const canvas = container.querySelector('canvas')!;
        const text = () => container.querySelector('.network-tooltip')?.textContent ?? '';
        for (let x = 0; x < 600 && !text().includes('weight:'); x += 10) {
            for (let y = 0; y < 400 && !text().includes('weight:'); y += 10) {
                fireEvent.pointerMove(canvas, { clientX: x, clientY: y });
            }
        }
        expect(text()).toContain('Positive weight: 0.500');
        act(() => publish(-1.25));
        expect(text()).toContain('Negative weight: -1.250');
        act(() => useLayoutStore.getState().setEdgeFilter('positive'));
        expect(text()).toBe('');
        act(() => useLayoutStore.getState().setEdgeFilter('all'));
    });

    it('names each layer in plain words', () => {
        updateCompiledForTest((compiled) => ({
            ...compiled,
            network: { ...compiled.network, hiddenLayers: [4, 1] },
        }));
        const { container } = render(<NetworkGraphCanvas />);
        const labels = [...container.querySelectorAll('.network-graph-layer-labels span')].map((label) => label.textContent);
        expect(labels).toEqual(['Inputs', '4 neurons', '1 neuron', 'Output']);
    });

    it('draws only the edges that the Lab asks for', () => {
        updateCompiledForTest((compiled) => ({ ...compiled, network: { ...compiled.network, hiddenLayers: [2] } }));
        updateFrameBuffer({
            weights: new Float32Array([0.3, -0.5, 1.7, -0.2, 0.9, -2.4]),
            biases: new Float32Array([0.1, -0.1, 0.05]),
            weightLayout: { layerSizes: [2, 2, 1] },
        });
        act(() => useTrainingStore.setState(getFrameVersions()));
        const curve = vi.fn();
        vi.stubGlobal('Path2D', class { moveTo() {} lineTo() {} closePath() {} arc() {} bezierCurveTo = curve; });
        render(<NetworkGraphCanvas />);
        const edges = (change: () => void) => { curve.mockClear(); act(change); return curve.mock.calls.length; };
        const { setEdgeFilter } = useLayoutStore.getState();
        const strong = edges(() => setEdgeFilter('strong'));
        const negative = edges(() => setEdgeFilter('negative'));
        const all = edges(() => setEdgeFilter('all'));
        vi.unstubAllGlobals();
        // Neuron outlines are curves too, and the same in every case.
        expect([negative - strong, all - strong]).toEqual([1, 4]);
    });

    function publishWeights(weights: number[], hidden = 2) {
        act(() => {
            updateFrameBuffer({
                weights: new Float32Array(weights),
                biases: new Float32Array(hidden + 1),
                weightLayout: { layerSizes: [2, hidden, 1] },
            });
            useTrainingStore.setState(getFrameVersions());
        });
    }

    /** Renders a 2-2-1 graph and counts changed-edge strokes caused by an action. */
    function renderCountingHighlights() {
        updateCompiledForTest((compiled) => ({ ...compiled, network: { ...compiled.network, hiddenLayers: [2] } }));
        const ctx = createMockContext();
        let highlights = 0;
        ctx.stroke = vi.fn(() => {
            if (ctx.strokeStyle.endsWith('0.95)')) highlights++;
        });
        HTMLCanvasElement.prototype.getContext = vi.fn(
            () => ctx as unknown as CanvasRenderingContext2D,
        ) as unknown as typeof HTMLCanvasElement.prototype.getContext;
        vi.stubGlobal('Path2D', class { moveTo() {} lineTo() {} closePath() {} arc() {} bezierCurveTo() {} });
        render(<StrictMode><NetworkGraphCanvas /></StrictMode>);
        return (change: () => void) => {
            highlights = 0;
            change();
            return highlights;
        };
    }

    const WEIGHTS_A = [0.3, -0.5, 0.7, -0.2, 0.9, -0.4];
    const WEIGHTS_B = [0.8, -0.5, 0.7, -0.2, 0.9, -0.4];

    it('keeps changed connections highlighted until the next weights arrive', () => {
        const highlights = renderCountingHighlights();
        expect(highlights(() => publishWeights(WEIGHTS_A))).toBe(0);
        expect(highlights(() => publishWeights(WEIGHTS_B))).toBe(1);
        expect(highlights(() => act(() => useLayoutStore.setState({ graphView: 'activations' })))).toBe(1);
        expect(highlights(() => act(() => useTrainingStore.setState({ neuronGridsVersion: -1 })))).toBe(1);
        expect(highlights(() => publishWeights(WEIGHTS_B))).toBe(0);
        vi.unstubAllGlobals();
    });

    it('highlights weights that changed in place', () => {
        const highlights = renderCountingHighlights();
        const weights = new Float32Array(WEIGHTS_A);
        const publish = () => act(() => {
            updateFrameBuffer({ weights, biases: new Float32Array(3), weightLayout: { layerSizes: [2, 2, 1] } });
            useTrainingStore.setState(getFrameVersions());
        });
        publish();
        weights[0] = 0.8;
        expect(highlights(publish)).toBe(1);
        vi.unstubAllGlobals();
    });

    it('drops the highlight when the network shape or model generation changes', () => {
        const highlights = renderCountingHighlights();
        publishWeights(WEIGHTS_A);
        publishWeights(WEIGHTS_B);
        const reshaped = highlights(() => {
            act(() => updateCompiledForTest((compiled) => ({ ...compiled, network: { ...compiled.network, hiddenLayers: [3] } })));
            publishWeights([...WEIGHTS_A, 0.1, 0.2, 0.3], 3);
        });
        expect(reshaped).toBe(0);
        expect(highlights(() => publishWeights([...WEIGHTS_B, 0.1, 0.2, 0.3], 3))).toBe(1);
        act(() => useTrainingStore.setState({ evidenceGenerationId: 2 }));
        expect(highlights(() => act(() => useLayoutStore.setState({ graphView: 'activations' })))).toBe(0);
        act(() => useTrainingStore.setState({ evidenceGenerationId: null }));
        vi.unstubAllGlobals();
    });

    it('keeps architecture edit controls out of the topology stage', () => {
        updateCompiledForTest((compiled) => ({
            ...compiled,
            network: { ...compiled.network, hiddenLayers: [2] },
        }));
        render(<NetworkGraphCanvas />);

        expect(screen.queryByRole('button', { name: /Add neuron to hidden layer/i })).not.toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /Remove neuron from hidden layer/i })).not.toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /Remove hidden layer/i })).not.toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /Add hidden layer/i })).not.toBeInTheDocument();
    });

    it('shows where a lesson wants a hidden layer', () => {
        updateCompiledForTest((compiled) => ({
            ...compiled,
            network: { ...compiled.network, hiddenLayers: [] },
        }));
        useLayoutStore.setState({
            activeLessonId: 'lesson-xor-hidden-layers',
            activeLessonStepIndex: 1,
        });

        render(<NetworkGraphCanvas />);

        expect(screen.getByText('Add hidden layer here')).toBeInTheDocument();
    });
});

describe('NetworkGraphCanvas fit and refit', () => {
    const originalGetContext = HTMLCanvasElement.prototype.getContext;
    const originalResizeObserver = window.ResizeObserver;
    let resize: (width: number, height: number) => void = () => {};

    beforeEach(() => {
        resetFrameBuffer();
        useLayoutStore.setState({ activeLessonId: null, activeLessonStepIndex: null });
        installPreparedForTest(BASE_PREPARED);
        setHidden([4, 4]);
        HTMLCanvasElement.prototype.getContext = vi.fn(
            () => createMockContext() as unknown as CanvasRenderingContext2D,
        ) as unknown as typeof HTMLCanvasElement.prototype.getContext;
        let frames: FrameRequestCallback[] = [];
        vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => frames.push(callback));
        class ResizeObserverMock {
            constructor(callback: ResizeObserverCallback) {
                resize = (width, height) => act(() => {
                    callback([{ contentRect: { width, height } } as ResizeObserverEntry], this as unknown as ResizeObserver);
                    const due = frames;
                    frames = [];
                    due.forEach((frame) => frame(0));
                });
            }
            observe() {}
            disconnect() {}
        }
        Object.defineProperty(window, 'ResizeObserver', { configurable: true, value: ResizeObserverMock });
    });

    afterEach(() => {
        vi.unstubAllGlobals();
        HTMLCanvasElement.prototype.getContext = originalGetContext;
        Object.defineProperty(window, 'ResizeObserver', { configurable: true, value: originalResizeObserver });
    });

    function setHidden(hiddenLayers: number[]) {
        updateCompiledForTest((compiled) => ({ ...compiled, network: { ...compiled.network, hiddenLayers } }));
    }
    const nodeWidth = (root: HTMLElement) => Number.parseFloat(root.querySelector<HTMLElement>('[data-neuron-key="1:0"]')!.style.width);
    const wheel = (root: HTMLElement, deltaY: number) => fireEvent.wheel(root.querySelector('.network-graph-plot > canvas')!, { deltaY });
    const controls = () => screen.queryByRole('group', { name: 'Graph view controls' });
    const nodeLeft = (root: HTMLElement, key: string) => {
        const style = root.querySelector<HTMLElement>(`[data-neuron-key="${key}"]`)!.style;
        return Number.parseFloat(style.left) + Number.parseFloat(style.width) / 2;
    };
    const plotMin = (root: HTMLElement) => root.querySelector<HTMLElement>('.network-graph-container')!
        .style.getPropertyValue('--graph-plot-min');

    it('offers zoom buttons only while part of the network is out of view or the view was changed', () => {
        const { container } = render(<NetworkGraphCanvas />);
        resize(800, 400);
        expect(controls()).toBeNull();
        wheel(container, -100);
        fireEvent.click(screen.getByRole('button', { name: 'Fit graph to view' }));
        expect(controls()).toBeNull();
        act(() => setHidden([8, 8, 8, 8, 8, 8]));
        resize(358, 288);
        expect(controls()).not.toBeNull();
    });

    it('refits an untouched view when the plot is resized', () => {
        const { container } = render(<NetworkGraphCanvas />);
        resize(800, 400);
        const wide = nodeLeft(container, '3:0');
        resize(358, 288);
        expect(nodeLeft(container, '3:0')).toBeLessThanOrEqual(358);
        resize(800, 400);
        expect(nodeLeft(container, '3:0')).toBe(wide);
    });

    it('keeps a manual zoom across resizes until Fit is used', () => {
        const { container } = render(<NetworkGraphCanvas />);
        resize(800, 400);
        const fittedWidth = nodeWidth(container);
        wheel(container, -100);
        expect(nodeWidth(container)).toBe(fittedWidth * 1.25);
        resize(358, 288);
        const zoomedWidth = nodeWidth(container);
        fireEvent.click(screen.getByRole('button', { name: 'Zoom out graph' }));
        expect(nodeWidth(container)).toBeLessThan(zoomedWidth);
        fireEvent.click(screen.getByRole('button', { name: 'Zoom in graph' }));
        expect(nodeWidth(container)).toBe(zoomedWidth);
        fireEvent.click(screen.getByRole('button', { name: 'Fit graph to view' }));
        expect(nodeWidth(container)).toBeLessThan(zoomedWidth);
        const fitted = nodeLeft(container, '0:0');
        resize(800, 400);
        expect(nodeLeft(container, '0:0')).not.toBe(fitted);
    });

    it('keeps refitting, and leaves the wheel to the page, when zoom is already at its limit', () => {
        setHidden([8, 8, 8, 8, 8, 8]);
        const { container } = render(<NetworkGraphCanvas />);
        resize(358, 544);
        const smallest = nodeWidth(container);
        fireEvent.click(screen.getByRole('button', { name: 'Zoom out graph' }));
        expect(nodeWidth(container)).toBe(smallest);
        // fireEvent returns false when the handler prevented the default scroll.
        expect(wheel(container, 100)).toBe(true);
        resize(1600, 800);
        expect(controls()).toBeNull();
        expect(wheel(container, 100)).toBe(false);
    });

    it('keeps a manual pan across resizes', () => {
        const { container } = render(<NetworkGraphCanvas />);
        resize(800, 400);
        const canvas = container.querySelector('canvas')!;
        const pointer = (type: string, clientX: number) => fireEvent(canvas, Object.assign(
            new MouseEvent(type, { bubbles: true, clientX, clientY: 5, button: 0 }), { pointerId: 1 }));
        const before = nodeLeft(container, '0:0');
        pointer('pointerdown', 5);
        pointer('pointermove', 45);
        pointer('pointerup', 45);
        expect(nodeLeft(container, '0:0')).toBe(before + 40);
        resize(801, 400);
        expect(nodeLeft(container, '0:0')).toBe(before + 40);
    });

    it('refits after a topology change even when the view was adjusted', () => {
        const { container } = render(<NetworkGraphCanvas />);
        resize(800, 400);
        wheel(container, -100);
        expect(controls()).not.toBeNull();
        act(() => setHidden([4]));
        expect(controls()).toBeNull();
    });

    it('derives the minimum plot height from the largest layer only', () => {
        const { container } = render(<NetworkGraphCanvas />);
        const small = Number.parseFloat(plotMin(container));
        act(() => setHidden([16, 4]));
        const large = plotMin(container);
        expect(Number.parseFloat(large)).toBeGreaterThanOrEqual(15 * 64 + 56);
        expect(small).toBeLessThan(336);
        resize(358, 288);
        expect(plotMin(container)).toBe(large);
    });

    it('opens a network too wide for the plot at the input layer and says more can be reached', () => {
        setHidden([4, 4, 4, 4, 4, 4]);
        const { container } = render(<NetworkGraphCanvas />);
        resize(358, 320);
        expect(nodeLeft(container, '0:0')).toBeGreaterThanOrEqual(22);
        expect(nodeLeft(container, '0:0')).toBeLessThan(60);
        expect(container.querySelector('.network-graph-more')).toHaveTextContent('More layers');
        resize(1200, 400);
        expect(container.querySelector('.network-graph-more')).toBeNull();
    });
});

describe('network topology helpers', () => {
    it('classifies neuron activity from activation grids', () => {
        expect(classifyNeuronActivity(new Float32Array(20).fill(0), 'relu')).toBe('low');
        expect(classifyNeuronActivity(new Float32Array(20).fill(0.99), 'sigmoid')).toBe('saturated');
        expect(classifyNeuronActivity(new Float32Array([0.1, 0.2, 0.3, 0.4]), 'tanh')).toBeNull();
    });

    it('selects the most changed edges from consecutive weight snapshots', () => {
        const keys = computeChangedEdgeKeys(
            new Float32Array([0, 0, 0, 0]),
            new Float32Array([0.01, 1, 0.02, 0.03]),
            [2, 2],
        );

        expect(keys.has('1:0:1')).toBe(true);
    });
});

describe('networkGraphPainter helpers', () => {
    const nodePositions = [
        [{ x: 10, y: 100 }],
        [{ x: 110, y: 100 }],
    ];

    it('hitTestNode returns the layer/node under the cursor', () => {
        const hit = hitTestNode(10, 100, nodePositions);
        expect(hit).toEqual({ layerIdx: 0, nodeIdx: 0 });
    });

    it('hitTestNode returns null outside any node', () => {
        const hit = hitTestNode(500, 500, nodePositions);
        expect(hit).toBeNull();
    });

    it('hitTestEdge returns null when there is no flat view', () => {
        const hit = hitTestEdge(60, 100, nodePositions, null);
        expect(hit).toBeNull();
    });

    it('hitTestEdge picks an edge near the bezier midpoint', () => {
        const flat = {
            weights: new Float32Array([0.5]),
            biases: new Float32Array([0]),
            layerSizes: [1, 1],
        };
        const hit = hitTestEdge(60, 100, nodePositions, flat);
        expect(hit).not.toBeNull();
        expect(hit?.layerIdx).toBe(1);
        expect(hit?.weight).toBeCloseTo(0.5);
    });

    it('hitTestEdge reads weights from later flat-buffer layers', () => {
        const multiLayerNodePositions = [
            [{ x: 10, y: 100 }],
            [{ x: 110, y: 100 }],
            [{ x: 210, y: 100 }],
        ];
        const flat = {
            weights: new Float32Array([0.25, -0.75]),
            biases: new Float32Array([0.1, -0.2]),
            layerSizes: [1, 1, 1],
        };

        const hit = hitTestEdge(160, 100, multiLayerNodePositions, flat);

        expect(hit).toEqual({
            layerIdx: 2,
            nodeIdx: 0,
            prevIdx: 0,
            weight: expect.closeTo(-0.75),
        });
    });

    it('paintEdges / paintNodes do not throw on an empty network', () => {
        const ctx = createMockContext() as unknown as CanvasRenderingContext2D;
        expect(() => paintEdges(ctx, nodePositions, null, null)).not.toThrow();
        expect(() => paintNodes(ctx, nodePositions, null)).not.toThrow();
    });

    it('defines edge filter options used by the graph legend', () => {
        expect(edgeFilterOptions.map((option) => option.id)).toEqual(['all', 'strong', 'positive', 'negative']);
        expect(edgeFilterOptions.map((option) => option.label)).toEqual(['All', 'Strong', 'Positive', 'Negative']);
    });

    it('filters edges by sign and strong magnitude', () => {
        expect(shouldRenderEdge(0.2, 'all')).toBe(true);
        expect(shouldRenderEdge(0.2, 'strong')).toBe(false);
        expect(shouldRenderEdge(1.6, 'strong')).toBe(true);
        expect(shouldRenderEdge(0.7, 'positive')).toBe(true);
        expect(shouldRenderEdge(-0.7, 'positive')).toBe(false);
        expect(shouldRenderEdge(-0.7, 'negative')).toBe(true);
    });
});
