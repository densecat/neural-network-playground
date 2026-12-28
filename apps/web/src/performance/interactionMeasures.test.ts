import { describe, expect, it } from 'vitest';
import {
    APP_PERFORMANCE_MEASURE_PREFIX,
    createAppMeasureName,
} from './interactionMeasures.ts';

describe('interaction performance measures', () => {
    it('prefixes app-owned measure names', () => {
        expect(createAppMeasureName('tooltip-show:example')).toBe(
            'nn-playground:tooltip-show:example',
        );
        expect(APP_PERFORMANCE_MEASURE_PREFIX).toBe('nn-playground:');
    });
});
