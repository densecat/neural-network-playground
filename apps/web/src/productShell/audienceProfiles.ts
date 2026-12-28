export const AUDIENCE_MODES = Object.freeze(['beginner', 'explore', 'lab'] as const);

/** Stored preference values; the interface calls them More, Standard and Compact guidance. */
export type AudienceMode = (typeof AUDIENCE_MODES)[number];
export type GuidanceLevel = 'high' | 'standard' | 'compact';

export const GUIDANCE_LEVELS: Readonly<Record<AudienceMode, GuidanceLevel>> = Object.freeze({
    beginner: 'high',
    explore: 'standard',
    lab: 'compact',
});

export function isAudienceMode(value: unknown): value is AudienceMode {
    return typeof value === 'string' && AUDIENCE_MODES.includes(value as AudienceMode);
}
