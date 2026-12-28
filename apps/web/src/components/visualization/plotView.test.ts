import { describe, expect, it } from 'vitest';
import { plotExtent } from './plotView.ts';

const dot = (x: number, y: number) => ({ x, y, label: 0 });

describe('plotExtent', () => {
    it('holds every dot of both splits with a margin', () => {
        expect(plotExtent([dot(0.1, -0.5)], [dot(0.6, 0)])).toBeCloseTo(0.69);
    });

    it('never leaves the full plane or zooms in on a tiny cluster', () => {
        expect(plotExtent([dot(1, 0)])).toBe(1);
        expect(plotExtent([dot(0.01, 0)])).toBe(0.4);
        expect(plotExtent([], [])).toBe(1);
    });
});
