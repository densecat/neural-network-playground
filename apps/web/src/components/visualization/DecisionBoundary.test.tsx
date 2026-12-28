import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, render, screen } from '@testing-library/react';
import { DecisionBoundaryCanvas } from './DecisionBoundaryCanvas.tsx';
import { useDecisionBoundaryModel, type UseDecisionBoundaryModelInput } from './useDecisionBoundaryModel.ts';
function DecisionBoundary(props: UseDecisionBoundaryModelInput) {
    return <DecisionBoundaryCanvas model={useDecisionBoundaryModel(props)} />;
}
import { classifyPointFromGrid } from './DecisionBoundaryCanvas.tsx';
import {
    resetFrameBuffer,
    updateFrameBuffer,
    getFrameVersions,
} from '../../worker/frameBuffer.ts';
import { useTrainingStore } from '../../store/useTrainingStore.ts';
import { usePlaygroundStore } from '../../store/usePlaygroundStore.ts';
import { PREPARED_PRESETS } from '@nn-playground/shared';

const BINARY_PREPARED = PREPARED_PRESETS.find((entry) => entry.id === 'single-neuron')!.prepared;
const MULTICLASS_PREPARED = PREPARED_PRESETS.find(
    (entry) => entry.id === 'three-class-clusters',
)!.prepared;

const drawImage = vi.fn();
const putImageData = vi.fn();

function createMockContext() {
    return {
        createImageData: (width: number, height: number) => ({
            width,
            height,
            data: new Uint8ClampedArray(width * height * 4),
        }),
        putImageData,
        drawImage,
        fillRect: vi.fn(),
        beginPath: vi.fn(),
        moveTo: vi.fn(),
        lineTo: vi.fn(),
        arc: vi.fn(),
        fill: vi.fn(),
        stroke: vi.fn(),
        save: vi.fn(),
        restore: vi.fn(),
        clearRect: vi.fn(),
        setTransform: vi.fn(),
        globalCompositeOperation: 'source-over' as GlobalCompositeOperation,
        imageSmoothingEnabled: false,
        imageSmoothingQuality: 'low' as const,
        fillStyle: '',
        strokeStyle: '',
        lineWidth: 1,
        shadowColor: '',
        shadowBlur: 0,
        shadowOffsetX: 0,
        shadowOffsetY: 0,
    };
}

describe('DecisionBoundary', () => {
    const originalGetContext = HTMLCanvasElement.prototype.getContext;
    const originalRequestAnimationFrame = window.requestAnimationFrame;
    const originalCancelAnimationFrame = window.cancelAnimationFrame;
    const originalResizeObserver = window.ResizeObserver;

    beforeEach(() => {
        drawImage.mockClear();
        putImageData.mockClear();
        resetFrameBuffer();
        useTrainingStore.setState({
            frameVersion: 0,
            trainPoints: [],
            testPoints: [],
            multiclassBoundaryVersion: 0,
        });
        usePlaygroundStore.setState({
            access: { status: 'ready', prepared: BINARY_PREPARED },
        });

        HTMLCanvasElement.prototype.getContext = vi.fn(
            () => createMockContext() as unknown as CanvasRenderingContext2D,
        ) as unknown as typeof HTMLCanvasElement.prototype.getContext;
        window.requestAnimationFrame = vi.fn(() => 1);
        window.cancelAnimationFrame = vi.fn();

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
        window.requestAnimationFrame = originalRequestAnimationFrame;
        window.cancelAnimationFrame = originalCancelAnimationFrame;

        Object.defineProperty(window, 'ResizeObserver', {
            configurable: true,
            value: originalResizeObserver,
        });
    });

    it('repaints immediately when a streamed frame arrives', () => {
        updateFrameBuffer({
            outputGrid: new Float32Array([0, 0.25, 0.75, 1]),
            gridSize: 2,
        });
        useTrainingStore.setState(getFrameVersions());

        render(
            <DecisionBoundary
                trainPoints={[{ x: -0.5, y: 0.5, label: 0 }]}
                testPoints={[]}
                showTestData={false}
                discretize={false}
            />,
        );

        expect(drawImage).toHaveBeenCalledTimes(1);

        act(() => {
            updateFrameBuffer({
                outputGrid: new Float32Array([1, 0.75, 0.25, 0]),
                gridSize: 2,
            });
            useTrainingStore.setState(getFrameVersions());
        });

        expect(drawImage).toHaveBeenCalledTimes(2);
        expect(window.requestAnimationFrame).not.toHaveBeenCalled();
    });

    it('paints scalar grids in smooth and discrete modes', () => {
        updateFrameBuffer({
            outputGrid: new Float32Array([0.25, 0.75, 0.25, 0.75]),
            gridSize: 2,
        });
        useTrainingStore.setState(getFrameVersions());
        const { rerender } = render(
            <DecisionBoundary
                trainPoints={[{ x: -0.5, y: 0.5, label: 0 }]}
                testPoints={[]}
                showTestData={false}
                discretize={false}
            />,
        );
        const smoothPixels = Array.from(
            (putImageData.mock.calls.at(-1)?.[0] as ImageData).data,
        );

        rerender(
            <DecisionBoundary
                trainPoints={[{ x: -0.5, y: 0.5, label: 0 }]}
                testPoints={[]}
                showTestData={false}
                discretize
            />,
        );
        const discretePixels = Array.from(
            (putImageData.mock.calls.at(-1)?.[0] as ImageData).data,
        );

        expect(smoothPixels).not.toEqual(discretePixels);
        expect(drawImage).toHaveBeenCalledTimes(2);
    });

    it('renders uncertainty, misclassification, and split overlay badges when requested', () => {
        const { rerender, container } = render(
            <DecisionBoundary
                trainPoints={[{ x: 0, y: 0, label: 0 }]}
                testPoints={[]}
                showTestData={false}
                discretize={false}
                overlayMode="uncertainty"
            />,
        );

        expect(container.querySelector('[data-overlay-mode="uncertainty"]')).not.toBeNull();

        rerender(
            <DecisionBoundary
                trainPoints={[{ x: 0, y: 0, label: 0 }]}
                testPoints={[]}
                showTestData={false}
                discretize={false}
                overlayMode="misclassification"
            />,
        );

        expect(container.querySelector('[data-overlay-mode="misclassification"]')).not.toBeNull();

        rerender(
            <DecisionBoundary
                trainPoints={[{ x: 0, y: 0, label: 0 }]}
                testPoints={[{ x: 0.5, y: 0.5, label: 1 }]}
                showTestData={false}
                discretize={false}
                overlayMode="split"
            />,
        );

        expect(container.querySelector('[data-overlay-mode="split"]')).not.toBeNull();
    });

    it('describes the selected overlay mode for assistive technology', () => {
        const { rerender } = render(
            <DecisionBoundary
                trainPoints={[{ x: 0, y: 0, label: 0 }]}
                testPoints={[]}
                showTestData={false}
                discretize={false}
                overlayMode="uncertainty"
            />,
        );

        const canvas = screen.getByRole('img', {
            name: /decision boundary visualization/i,
        });
        expect(canvas).toHaveAttribute('data-decision-boundary-canvas');
        const descriptionId = canvas.getAttribute('aria-describedby');

        expect(descriptionId).toBeTruthy();
        expect(document.getElementById(descriptionId ?? '')).toHaveTextContent(/least sure/i);

        rerender(
            <DecisionBoundary
                trainPoints={[{ x: 0, y: 0, label: 0 }]}
                testPoints={[{ x: 0.5, y: 0.5, label: 1 }]}
                showTestData={true}
                discretize={false}
                overlayMode="misclassification"
            />,
        );

        expect(document.getElementById(descriptionId ?? '')).toHaveTextContent(/visible test points/i);
    });

    it('does not render binary legend copy for multiclass classification labels', () => {
        render(
            <DecisionBoundary
                trainPoints={[
                    { x: -0.5, y: 0.5, label: 0 },
                    { x: 0, y: 0, label: 1 },
                    { x: 0.5, y: -0.5, label: 2 },
                ]}
                testPoints={[]}
                showTestData={false}
                discretize={false}
            />,
        );

        expect(screen.getByText('Binary decision boundary unavailable')).toBeInTheDocument();
        expect(screen.getByText(/supports two-class outputs/i)).toBeInTheDocument();
        expect(screen.queryByText('Negative')).not.toBeInTheDocument();
        expect(screen.queryByText('Positive')).not.toBeInTheDocument();
    });

    it('guards binary boundary copy when hidden test data contains multiclass labels', () => {
        render(
            <DecisionBoundary
                trainPoints={[
                    { x: -0.5, y: 0.5, label: 0 },
                    { x: 0, y: 0, label: 1 },
                ]}
                testPoints={[{ x: 0.5, y: -0.5, label: 2 }]}
                showTestData={false}
                discretize={false}
            />,
        );

        expect(screen.getByText('Binary decision boundary unavailable')).toBeInTheDocument();
        expect(screen.queryByText('Negative')).not.toBeInTheDocument();
        expect(screen.queryByText('Positive')).not.toBeInTheDocument();
    });

    it('guards binary boundary copy for multiclass output configs even with binary labels', () => {
        usePlaygroundStore.setState({
            access: { status: 'ready', prepared: MULTICLASS_PREPARED },
        });

        render(
            <DecisionBoundary
                trainPoints={[
                    { x: -0.5, y: 0.5, label: 0 },
                    { x: 0, y: 0, label: 1 },
                ]}
                testPoints={[]}
                showTestData={false}
                discretize={false}
            />,
        );

        expect(screen.getByText('Binary decision boundary unavailable')).toBeInTheDocument();
        expect(screen.queryByText('Negative')).not.toBeInTheDocument();
        expect(screen.queryByText('Positive')).not.toBeInTheDocument();
    });

    it('renders bounded multiclass boundary data and describes its confidence', () => {
        usePlaygroundStore.setState({
            access: { status: 'ready', prepared: MULTICLASS_PREPARED },
        });
        updateFrameBuffer({
            gridSize: 2,
            multiclassClassGrid: new Uint8Array([0, 1, 2, 2]),
            multiclassConfidenceGrid: new Float32Array([0.9, 0.62, 0.74, 0.58]),
            multiclassBoundaryLayout: {
                gridSize: 2,
                classCount: 3,
                classLabels: [0, 1, 2],
            },
        });
        useTrainingStore.setState(getFrameVersions());

        render(
            <DecisionBoundary
                trainPoints={[
                    { x: -0.5, y: 0.5, label: 0 },
                    { x: 0, y: 0, label: 1 },
                    { x: 0.5, y: -0.5, label: 2 },
                ]}
                testPoints={[]}
                showTestData={false}
                discretize={false}
            />,
        );

        const canvas = screen.getByRole('img', {
            name: /multiclass decision boundary/i,
        });
        expect(canvas).toHaveAttribute('data-decision-boundary-canvas');
        const descriptionId = canvas.getAttribute('aria-describedby');

        expect(screen.queryByText('Binary decision boundary unavailable')).not.toBeInTheDocument();
        expect(screen.getByText('Blue')).toBeInTheDocument();
        expect(screen.getByText('Orange')).toBeInTheDocument();
        expect(screen.getByText('Green')).toBeInTheDocument();
        expect(document.getElementById(descriptionId ?? '')).toHaveTextContent(/25% of cells are below 60% confidence/i);
        expect(drawImage).toHaveBeenCalledTimes(1);
    });

    it('discretizes multiclass output into flat colors while preserving all three classes', () => {
        usePlaygroundStore.setState({ access: { status: 'ready', prepared: MULTICLASS_PREPARED } });
        updateFrameBuffer({ gridSize: 2, multiclassClassGrid: new Uint8Array([0, 1, 2, 2]),
            multiclassConfidenceGrid: new Float32Array([0.5, 0.5, 0.4, 0.9]),
            multiclassBoundaryLayout: { gridSize: 2, classCount: 3, classLabels: [0, 1, 2] } });
        useTrainingStore.setState(getFrameVersions());
        const props = { trainPoints: [{ x: 0, y: 0, label: 0 }], testPoints: [], showTestData: false };
        const { rerender } = render(<DecisionBoundary {...props} discretize={false} />);
        const smooth = Array.from((putImageData.mock.calls.at(-1)![0] as ImageData).data);
        rerender(<DecisionBoundary {...props} discretize />);
        const discrete = Array.from((putImageData.mock.calls.at(-1)![0] as ImageData).data);
        expect(discrete).not.toEqual(smooth);
        expect(discrete.slice(8, 12)).toEqual(discrete.slice(12, 16));
        expect(new Set([discrete.slice(0, 4).join(), discrete.slice(4, 8).join(), discrete.slice(8, 12).join()]).size).toBe(3);
    });

    it('repaints when the multiclass boundary frame version changes', () => {
        usePlaygroundStore.setState({
            access: { status: 'ready', prepared: MULTICLASS_PREPARED },
        });
        updateFrameBuffer({
            gridSize: 2,
            multiclassClassGrid: new Uint8Array([0, 1, 2, 2]),
            multiclassConfidenceGrid: new Float32Array([0.9, 0.62, 0.74, 0.58]),
            multiclassBoundaryLayout: {
                gridSize: 2,
                classCount: 3,
                classLabels: [0, 1, 2],
            },
        });
        useTrainingStore.setState(getFrameVersions());

        render(
            <DecisionBoundary
                trainPoints={[
                    { x: -0.5, y: 0.5, label: 0 },
                    { x: 0, y: 0, label: 1 },
                    { x: 0.5, y: -0.5, label: 2 },
                ]}
                testPoints={[]}
                showTestData={false}
                discretize={false}
            />,
        );
        expect(drawImage).toHaveBeenCalledTimes(1);

        act(() => {
            updateFrameBuffer({
                gridSize: 2,
                multiclassClassGrid: new Uint8Array([2, 2, 1, 0]),
                multiclassConfidenceGrid: new Float32Array([0.82, 0.76, 0.69, 0.61]),
                multiclassBoundaryLayout: {
                    gridSize: 2,
                    classCount: 3,
                    classLabels: [0, 1, 2],
                },
            });
            useTrainingStore.setState(getFrameVersions());
        });

        expect(drawImage).toHaveBeenCalledTimes(2);
    });

    it('classifies a point from the nearest decision grid cell', () => {
        const grid = new Float32Array([
            0.1, 0.8,
            0.2, 0.9,
        ]);

        expect(classifyPointFromGrid({ x: -1, y: 1, label: 0 }, grid, 2)).toBe(0);
        expect(classifyPointFromGrid({ x: 1, y: -1, label: 0 }, grid, 2)).toBe(1);
    });
});
