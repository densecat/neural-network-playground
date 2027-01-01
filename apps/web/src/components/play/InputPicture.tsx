import { memo, useEffect, useMemo, useRef } from 'react';
import type { FeatureSpec } from '@nn-playground/engine';
import { readPlotPalette, useThemeStore } from '../../store/theme.ts';
import { hexRgb, writeFieldColors } from '../visualization/plotColors.ts';

const SIZE = 32;

/** What one input sees across the part of the plane the plots show, from its lowest value to its highest. */
export const InputPicture = memo(function InputPicture({ feature, extent }: { feature: FeatureSpec; extent: number }) {
    const theme = useThemeStore((state) => state.resolved);
    const ref = useRef<HTMLCanvasElement>(null);
    const values = useMemo(() => Float32Array.from({ length: SIZE * SIZE }, (_, i) => feature.fn(
        ((i % SIZE + .5) / SIZE * 2 - 1) * extent,
        (1 - (Math.floor(i / SIZE) + .5) / SIZE * 2) * extent,
    )), [feature, extent]);
    useEffect(() => {
        const ctx = ref.current?.getContext('2d');
        if (!ctx) return;
        const image = ctx.createImageData(SIZE, SIZE);
        writeFieldColors(values, image.data, hexRgb(readPlotPalette().background), [Math.min(...values), Math.max(...values)]);
        ctx.putImageData(image, 0, 0);
    }, [values, theme]);
    return <canvas ref={ref} width={SIZE} height={SIZE} aria-hidden="true" />;
});
