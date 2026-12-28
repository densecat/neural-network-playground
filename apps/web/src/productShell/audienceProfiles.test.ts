import { describe, expect, it } from 'vitest';
import { AUDIENCE_MODES, GUIDANCE_LEVELS, isAudienceMode } from './audienceProfiles.ts';

describe('audience modes', () => {
    it('maps every stored mode to its guidance level', () => {
        expect(AUDIENCE_MODES).toEqual(['beginner', 'explore', 'lab']);
        expect(GUIDANCE_LEVELS).toEqual({ beginner: 'high', explore: 'standard', lab: 'compact' });
    });

    it('accepts only supported audience mode values', () => {
        for (const mode of AUDIENCE_MODES) expect(isAudienceMode(mode)).toBe(true);
        expect(isAudienceMode('expert')).toBe(false);
        expect(isAudienceMode(null)).toBe(false);
    });
});
