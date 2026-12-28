export const APP_PERFORMANCE_MEASURE_PREFIX = 'nn-playground:';

export function createAppMeasureName(label: string): string {
    return `${APP_PERFORMANCE_MEASURE_PREFIX}${label}`;
}
