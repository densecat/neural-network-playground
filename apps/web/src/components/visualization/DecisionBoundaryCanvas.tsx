// ── Decision Boundary Heatmap (Canvas) ──
// Renders the neural network's prediction grid as a smooth heatmap
// with training/test data points overlaid.

import { useRef, useEffect, useCallback, useState, memo, useId } from 'react';
import { readPlotPalette, useThemeStore } from '../../store/theme.ts';
import { CLASS_COLORS, CLASS_RGB, fieldColor, hexRgb, writeFieldColors } from './plotColors.ts';
import type { DataPoint } from '@nn-playground/engine';
import { EmptyState } from '../common/EmptyState.tsx';
import type { DecisionBoundaryDisplayModel } from './decisionBoundaryModel.ts';

export {
    getDecisionOverlayCopy,
    type DecisionOverlayCopy,
    type DecisionOverlayMode,
} from './decisionBoundaryModel.ts';

// ── Constants ──
const TRAIN_RADIUS = 3.5;
const TEST_RADIUS = 3;
const POINT_STROKE_DARK = 'rgba(0,0,0,0.5)';
const POINT_STROKE_LIGHT = '#fff';
const HEATMAP_ALPHA = 255;
const UNCERTAINTY_THRESHOLD = 0.12;
const MULTICLASS_PALETTE = [
    { label: 'Class 0', color: CLASS_COLORS[0], rgb: CLASS_RGB[0] },
    { label: 'Class 1', color: CLASS_COLORS[1], rgb: CLASS_RGB[1] },
    { label: 'Class 2', color: CLASS_COLORS[2], rgb: CLASS_RGB[2] },
] as const;

export interface DecisionBoundaryCanvasProps {
    readonly model: DecisionBoundaryDisplayModel;
}

// ── Drawing helpers (pure functions, no hooks) ──

function drawHeatmap(
    ctx: CanvasRenderingContext2D,
    grid: ArrayLike<number>,
    canvasW: number,
    canvasH: number,
    discretize: boolean,
    tempCanvas: HTMLCanvasElement,
    imageData: ImageData,
    background: readonly number[],
    domain: readonly [number,number] = [0,1],
): void {
    const tempCtx = tempCanvas.getContext('2d')!;
    writeFieldColors(grid,imageData.data,background,domain,discretize);
    tempCtx.putImageData(imageData, 0, 0);

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(tempCanvas, 0, 0, canvasW, canvasH);
}

function writeMulticlassBoundaryImageData(
    classGrid: Uint8Array,
    confidenceGrid: Float32Array,
    imageData: ImageData,
    background: readonly number[],
    uncertain: boolean,
    discretize: boolean,
): void {
    for (let i = 0; i < classGrid.length; i++) {
        const palette = MULTICLASS_PALETTE[classGrid[i]] ?? MULTICLASS_PALETTE[0];
        const confidence = Math.max(0, Math.min(1, confidenceGrid[i]));
        const mix = uncertain ? 1-confidence : discretize ? 1 : 0.35 + confidence * 0.65;
        const idx = i * 4;
        imageData.data[idx] = Math.round(background[0] + (palette.rgb[0] - background[0]) * mix);
        imageData.data[idx + 1] = Math.round(background[1] + (palette.rgb[1] - background[1]) * mix);
        imageData.data[idx + 2] = Math.round(background[2] + (palette.rgb[2] - background[2]) * mix);
        imageData.data[idx + 3] = HEATMAP_ALPHA;
    }
}

function drawMulticlassHeatmap(
    ctx: CanvasRenderingContext2D,
    classGrid: Uint8Array,
    confidenceGrid: Float32Array,
    canvasW: number,
    canvasH: number,
    tempCanvas: HTMLCanvasElement,
    imageData: ImageData,
    background: readonly number[],
    uncertain: boolean,
    discretize: boolean,
): void {
    const tempCtx = tempCanvas.getContext('2d')!;
    writeMulticlassBoundaryImageData(classGrid, confidenceGrid, imageData, background, uncertain, discretize);
    tempCtx.putImageData(imageData, 0, 0);
    ctx.imageSmoothingEnabled = uncertain || !discretize;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(tempCanvas, 0, 0, canvasW, canvasH);
}

export function classifyPointFromGrid(
    point: DataPoint,
    grid: ArrayLike<number>,
    gridSize: number,
): 0 | 1 {
    const gx = Math.max(0, Math.min(gridSize - 1, Math.round(((point.x + 1) / 2) * (gridSize - 1))));
    const gy = Math.max(0, Math.min(gridSize - 1, Math.round((1 - (point.y + 1) / 2) * (gridSize - 1))));
    return grid[gy * gridSize + gx] >= 0.5 ? 1 : 0;
}

function writeUncertaintyOverlay(
    grid: ArrayLike<number>,
    imageData: ImageData,
): void {
    for (let i = 0; i < grid.length; i++) {
        const distance = Math.abs(grid[i] - 0.5);
        const strength = Math.max(0, 1 - distance / UNCERTAINTY_THRESHOLD);
        const idx = i * 4;
        imageData.data[idx] = 255;
        imageData.data[idx + 1] = 255;
        imageData.data[idx + 2] = 255;
        imageData.data[idx + 3] = Math.round(strength * 105);
    }
}

function drawUncertaintyOverlay(
    ctx: CanvasRenderingContext2D,
    grid: ArrayLike<number>,
    canvasW: number,
    canvasH: number,
    tempCanvas: HTMLCanvasElement,
    imageData: ImageData,
): void {
    const tempCtx = tempCanvas.getContext('2d')!;
    writeUncertaintyOverlay(grid, imageData);
    tempCtx.putImageData(imageData, 0, 0);
    ctx.save();
    ctx.globalCompositeOperation = 'screen';
    ctx.drawImage(tempCanvas, 0, 0, canvasW, canvasH);
    ctx.restore();
}

function drawMisclassificationOverlay(
    ctx: CanvasRenderingContext2D,
    points: DataPoint[],
    grid: ArrayLike<number>,
    gridSize: number,
    canvasW: number,
    canvasH: number,
    isTest: boolean,
    multiclass: boolean,
    background: readonly number[],
): void {
    const radius = (isTest ? TEST_RADIUS : TRAIN_RADIUS) + 4;
    ctx.save();
    // The field fades to the theme background, so the mark takes the opposite tone.
    ctx.strokeStyle = background[0] > 127 ? '#171a1b' : '#ffffff';
    ctx.lineWidth = isTest ? 1.5 : 2;

    for (const p of points) {
        if (!multiclass && p.label !== 0 && p.label !== 1) continue;
        const gx = Math.max(0,Math.min(gridSize-1,Math.round((p.x+1)/2*(gridSize-1))));
        const gy = Math.max(0,Math.min(gridSize-1,Math.round((1-p.y)/2*(gridSize-1))));
        if ((multiclass ? grid[gy*gridSize+gx] : classifyPointFromGrid(p, grid, gridSize)) === p.label) continue;
        const px = ((p.x + 1) / 2) * canvasW;
        const py = (1 - (p.y + 1) / 2) * canvasH;
        ctx.beginPath();
        ctx.arc(px, py, radius, 0, Math.PI * 2);
        ctx.stroke();
    }

    ctx.restore();
}

function drawPoints(
    ctx: CanvasRenderingContext2D,
    points: DataPoint[],
    canvasW: number,
    canvasH: number,
    isTest: boolean,
    multiclass: boolean,
    domain?: readonly [number,number],
    background: readonly number[] = [23,25,27],
): void {
    if (points.length === 0) return;

    const radius = isTest ? TEST_RADIUS : TRAIN_RADIUS;
    const batches = new Map<string, DataPoint[]>();

    for (const p of points) {
        const classIndex = Number.isInteger(p.label) ? p.label : -1;
        const color = domain ? `rgb(${fieldColor((p.label-domain[0])/(domain[1]-domain[0] || 1),background).join(',')})` : multiclass && classIndex >= 0 && classIndex < MULTICLASS_PALETTE.length
            ? MULTICLASS_PALETTE[classIndex].color
            : p.label >= 0.5 ? CLASS_COLORS[1] : CLASS_COLORS[0];
        const batch = batches.get(color);
        if (batch) {
            batch.push(p);
        } else {
            batches.set(color, [p]);
        }
    }

    const renderBatch = (batch: DataPoint[], color: string) => {
        if (batch.length === 0) return;

        ctx.fillStyle = color;
        ctx.beginPath();

        for (const p of batch) {
            const px = ((p.x + 1) / 2) * canvasW;
            const py = (1 - (p.y + 1) / 2) * canvasH;
            ctx.moveTo(px + radius, py);
            ctx.arc(px, py, radius, 0, Math.PI * 2);
        }

        // Add subtle shadow for premium look
        ctx.shadowColor = 'rgba(0, 0, 0, 0.4)';
        ctx.shadowBlur = 4;
        ctx.shadowOffsetX = 0;
        ctx.shadowOffsetY = 2;

        ctx.fill();

        // Reset shadow for stroke
        ctx.shadowColor = 'transparent';
        ctx.shadowBlur = 0;
        ctx.shadowOffsetX = 0;
        ctx.shadowOffsetY = 0;

        if (isTest) {
            ctx.strokeStyle = POINT_STROKE_LIGHT;
            ctx.lineWidth = 1;
        } else {
            ctx.strokeStyle = POINT_STROKE_DARK;
            ctx.lineWidth = 0.5;
        }
        ctx.stroke();
    };

    for (const [color, batch] of batches) {
        renderBatch(batch, color);
    }
}

function formatPercent(value: number): string {
    return `${Math.round(value * 100)}%`;
}

// ── Component ──

/** Paints the supplied accepted snapshot; only presentation theme is subscribed locally. */
export const DecisionBoundaryCanvas = memo(function DecisionBoundaryCanvas({ model }: DecisionBoundaryCanvasProps) {
    const theme = useThemeStore((state) => state.resolved);
    const containerRef = useRef<HTMLDivElement>(null);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const descriptionId = useId();

    // Off-screen resources (reused between frames)
    const tempCanvasRef = useRef<HTMLCanvasElement | null>(null);
    const imageDataRef = useRef<ImageData | null>(null);
    const overlayImageDataRef = useRef<ImageData | null>(null);
    const lastGridSizeRef = useRef(0);

    // Track container size for responsive canvas
    const [canvasSize, setCanvasSize] = useState(320);

    // Observe container size changes
    useEffect(() => {
        const container = containerRef.current;
        if (!container) return;

        const observer = new ResizeObserver((entries) => {
            for (const entry of entries) {
                const width = Math.round(entry.contentRect.width);
                if (width > 0) {
                    setCanvasSize(width);
                }
            }
        });

        observer.observe(container);
        // Set initial size
        const initialWidth = container.clientWidth;
        if (initialWidth > 0) {
            setCanvasSize(initialWidth);
        }

        return () => observer.disconnect();
    }, []);

    // Main paint callback – extracted so useEffect stays clean
    const paint = useCallback(() => {
        void theme; // Theme-only changes repaint accepted pixels without a worker request.
        const canvas = canvasRef.current;
        if (!canvas) return;

        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        const dpr = window.devicePixelRatio || 1;
        const logicalW = canvasSize;
        const logicalH = canvasSize;
        const physicalW = Math.round(logicalW * dpr);
        const physicalH = Math.round(logicalH * dpr);

        // Only resize the backing buffer when dimensions actually change
        if (canvas.width !== physicalW || canvas.height !== physicalH) {
            canvas.width = physicalW;
            canvas.height = physicalH;
        }

        // Reset transform and scale for DPR
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        // Clear to background
        const palette = readPlotPalette();
        const background = hexRgb(palette.background);
        ctx.fillStyle = palette.background;
        ctx.fillRect(0, 0, logicalW, logicalH);

        if (model.kind === 'multiclass') {
            if (!tempCanvasRef.current || lastGridSizeRef.current !== model.layout.gridSize) {
                const tc = document.createElement('canvas');
                tc.width = model.layout.gridSize;
                tc.height = model.layout.gridSize;
                tempCanvasRef.current = tc;
                imageDataRef.current = tc.getContext('2d')!.createImageData(model.layout.gridSize, model.layout.gridSize);
                overlayImageDataRef.current = tc.getContext('2d')!.createImageData(model.layout.gridSize, model.layout.gridSize);
                lastGridSizeRef.current = model.layout.gridSize;
            }

            drawMulticlassHeatmap(
                ctx,
                model.classGrid,
                model.confidenceGrid,
                logicalW,
                logicalH,
                tempCanvasRef.current!,
                imageDataRef.current!, background, model.overlayMode === 'uncertainty', model.discretize ?? false,
            );
        }

        if (model.kind === 'scalar' && model.grid && model.gridSize > 0) {
            // Allocate / reuse offscreen canvas + ImageData
            if (!tempCanvasRef.current || lastGridSizeRef.current !== model.gridSize) {
                const tc = document.createElement('canvas');
                tc.width = model.gridSize;
                tc.height = model.gridSize;
                tempCanvasRef.current = tc;
                imageDataRef.current = tc.getContext('2d')!.createImageData(model.gridSize, model.gridSize);
                overlayImageDataRef.current = tc.getContext('2d')!.createImageData(model.gridSize, model.gridSize);
                lastGridSizeRef.current = model.gridSize;
            }

            drawHeatmap(
                ctx,
                model.grid,
                logicalW,
                logicalH,
                model.discretize,
                tempCanvasRef.current!,
                imageDataRef.current!, background, model.valueDomain,
            );

            if (model.overlayMode === 'uncertainty' && overlayImageDataRef.current) {
                drawUncertaintyOverlay(
                    ctx,
                    model.grid,
                    logicalW,
                    logicalH,
                    tempCanvasRef.current!,
                    overlayImageDataRef.current,
                );
            }
        }

        // Rings go under the points, so each point keeps its class colour.
        if (model.kind === 'multiclass' && model.overlayMode === 'misclassification') {
            drawMisclassificationOverlay(ctx, model.trainPoints, model.classGrid, model.layout.gridSize, logicalW, logicalH, false, true, background);
            drawMisclassificationOverlay(ctx, model.visibleTestPoints, model.classGrid, model.layout.gridSize, logicalW, logicalH, true, true, background);
        }
        if (model.kind === 'scalar' && model.overlayMode === 'misclassification' && model.grid && model.gridSize > 0) {
            drawMisclassificationOverlay(ctx, model.trainPoints, model.grid, model.gridSize, logicalW, logicalH, false, false, background);
            drawMisclassificationOverlay(ctx, model.misclassificationTestPoints, model.grid, model.gridSize, logicalW, logicalH, true, false, background);
        }

        // Draw data points on top
        if (model.kind === 'scalar' || model.kind === 'multiclass') {
            drawPoints(ctx, model.trainPoints, logicalW, logicalH, false, model.kind === 'multiclass', model.kind === 'scalar' && model.taskKind === 'regression' ? model.valueDomain : undefined, background);
            drawPoints(ctx, model.visibleTestPoints, logicalW, logicalH, true, model.kind === 'multiclass', model.kind === 'scalar' && model.taskKind === 'regression' ? model.valueDomain : undefined, background);
        }
    }, [canvasSize, model, theme]);

    // Paint immediately after React commits the latest frame. Snapshot delivery
    // is already rAF-gated in workerBridge, so an extra rAF here can keep
    // canceling the pending paint while training is running.
    useEffect(() => {
        paint();
    }, [paint]);

    // ── Early-return AFTER all hooks ──
    if (model.kind === 'empty' || model.kind === 'unavailable') {
        return (
            <div className="decision-boundary" ref={containerRef}>
                <EmptyState
                    icon="🎯"
                    title={model.title}
                    description={model.description}
                />
            </div>
        );
    }

    if (model.kind === 'multiclass') {
        return (
            <div className="decision-boundary" ref={containerRef}>
                <canvas
                data-decision-boundary-canvas
                    ref={canvasRef}
                    style={{ width: '100%', height: '100%' }}
                    role="img"
                    aria-label="Multiclass decision boundary visualization showing predicted class regions and confidence"
                    aria-describedby={descriptionId}
                />
                <p id={descriptionId} className="sr-only">
                    {model.accessibleDescription}
                </p>
                <div className="decision-boundary__overlay-badge" data-overlay-mode="multiclass">
                    3 classes
                </div>
                <div className="decision-boundary__summary" aria-hidden="true">
                    <span>Dominant class: {model.summary.dominantLabel}</span>
                    <span>Average confidence: {formatPercent(model.summary.averageConfidence)}</span>
                </div>
                <div className="decision-boundary__legend">
                    {MULTICLASS_PALETTE.map((entry, index) => (
                        <div className="decision-boundary__legend-item" key={entry.label}>
                            <div className="decision-boundary__swatch" style={{ background: entry.color }} />
                            <span>Class {model.layout.classLabels[index]}</span>
                        </div>
                    ))}
                </div>
            </div>
        );
    }

    return (
        <div className="decision-boundary" ref={containerRef}>
            <canvas
                data-decision-boundary-canvas
                ref={canvasRef}
                style={{ width: '100%', height: '100%' }}
                role="img"
                aria-label={model.taskKind === 'regression' ? 'Continuous regression prediction field with numerical target values' : "Decision boundary visualization showing the neural network's classification regions"}
                aria-describedby={descriptionId}
            />
            <p id={descriptionId} className="sr-only">
                {model.accessibleDescription}
            </p>
            <div className="decision-boundary__overlay-badge" data-overlay-mode={model.overlayMode}>
                {model.overlayCopy.label}
            </div>
            <div className="decision-boundary__legend">
                <div className="decision-boundary__legend-item">
                    <div className="decision-boundary__swatch" style={{ background: CLASS_COLORS[0] }} />
                    <span>{model.taskKind === 'regression' ? `Value ${model.valueDomain?.[0].toFixed(2)}` : 'Class 0'}</span>
                </div>
                <div className="decision-boundary__legend-item">
                    <div className="decision-boundary__swatch" style={{ background: CLASS_COLORS[1] }} />
                    <span>{model.taskKind === 'regression' ? `Value ${model.valueDomain?.[1].toFixed(2)}` : 'Class 1'}</span>
                </div>
            </div>
        </div>
    );
});
