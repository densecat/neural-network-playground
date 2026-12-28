import { useMemo } from 'react';
import type { DataPoint } from '@nn-playground/engine';
import { useTrainingStore } from '../../store/useTrainingStore.ts';

const MARGIN = 1.15;
const SMALLEST = 0.4;

/** Half-width, in data units, of the square around the origin that holds every dot. The full plane is 1. */
export function plotExtent(...splits: readonly (readonly DataPoint[])[]): number {
    let reach = 0;
    for (const points of splits) for (const { x, y } of points) reach = Math.max(reach, Math.abs(x), Math.abs(y));
    return reach === 0 ? 1 : Math.min(1, Math.max(SMALLEST, reach * MARGIN));
}

/** Depends on the dots alone, so nothing zooms while a network learns. */
export function usePlotExtent(): number {
    const train = useTrainingStore((state) => state.trainPoints);
    const test = useTrainingStore((state) => state.testPoints);
    return useMemo(() => plotExtent(train, test), [train, test]);
}

/** Paints the visible middle of a picture that covers the full plane. */
export function drawVisiblePlane(ctx: CanvasRenderingContext2D, source: HTMLCanvasElement, extent: number, width: number, height: number): void {
    const inset = source.width * (1 - extent) / 2;
    const size = source.width * extent;
    ctx.drawImage(source, inset, inset, size, size, 0, 0, width, height);
}
