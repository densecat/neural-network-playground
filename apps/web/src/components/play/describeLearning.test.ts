import { describe, expect, it } from 'vitest';
import type { EvaluationPoint } from '@nn-playground/shared';
import { describeLearning } from './describeLearning.ts';

const at = (step: number, accuracy: number | undefined, dataLoss = 1) =>
    ({ model: { step }, test: { values: { accuracy, dataLoss } } }) as EvaluationPoint;

describe('describeLearning', () => {
    it('invites a first try before any training', () => {
        expect(describeLearning([], 2)).toBe('It has not tried yet. Press play.');
        expect(describeLearning([at(0, 0.5)], 2)).toBe('It has not tried yet. Press play.');
    });

    it.each([
        [2, 0.55, 'Just guessing.'], [2, 0.7, 'Getting warmer.'], [2, 0.95, 'Got it.'],
        [3, 0.4, 'Just guessing.'], [3, 0.6, 'Getting warmer.'],
    ])('judges %i classes at accuracy %f against chance', (classes, accuracy, text) => {
        expect(describeLearning([at(0, 1 / classes), at(500, accuracy)], classes)).toBe(text);
    });

    it('says stuck only after a long stretch without progress', () => {
        expect(describeLearning([at(0, 0.5), at(1000, 0.65), at(2900, 0.65)], 2)).toBe('Getting warmer.');
        expect(describeLearning([at(0, 0.5), at(1000, 0.65), at(3100, 0.655)], 2)).toMatch(/^Stuck/);
        expect(describeLearning([at(0, 0.5), at(1000, 0.65), at(3100, 0.7)], 2)).toBe('Getting warmer.');
    });

    it('judges number guessing by how far the loss fell', () => {
        const run = (loss: number) => describeLearning([at(0, undefined, 2), at(500, undefined, loss)], null);
        expect(run(1.9)).toBe('Just guessing.');
        expect(run(1)).toBe('Getting warmer.');
        expect(run(0.05)).toBe('Got it.');
    });

    it('keeps judging number guessing from the start after the rolling history drops it', () => {
        const recent = [at(5000, undefined, 0.05), at(9000, undefined, 0.05)];
        expect(describeLearning(recent, null, at(0, undefined, 2))).toBe('Got it.');
    });

    it('does not judge number guessing against a restored checkpoint', () => {
        expect(describeLearning([at(500, undefined, 0.05), at(600, undefined, 0.05)], null)).toBe('Carrying on from a saved point.');
    });
});
