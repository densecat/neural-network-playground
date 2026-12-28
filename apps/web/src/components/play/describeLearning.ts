import type { EvaluationPoint } from '@nn-playground/shared';
import type { DatasetId } from '@nn-playground/engine';

export const DATASET_QUESTIONS: Readonly<Record<DatasetId, string>> = {
    circle: 'Can it fence in the blue dots?',
    xor: 'Can it match opposite corners?',
    gauss: 'Can it split two clouds?',
    spiral: 'Can it untangle a spiral?',
    moons: 'Can it part two moons?',
    checkerboard: 'Can it learn a checkerboard?',
    rings: 'Can it see rings in rings?',
    heart: 'Can it find the heart?',
    'three-class-clusters': 'Can it tell three groups apart?',
    'reg-plane': 'Can it learn a slope?',
    'reg-gauss': 'Can it learn the hills?',
};

const STUCK_AFTER_STEPS = 3_000;
const STUCK_WINDOW_STEPS = 2_000;

/**
 * One plain sentence about how learning is going, from full evaluations only.
 * `evaluations` is a rolling window, so the first evaluation comes separately.
 */
export function describeLearning(
    evaluations: readonly EvaluationPoint[],
    classCount: number | null,
    first: EvaluationPoint | undefined = evaluations[0],
): string {
    const latest = evaluations.at(-1);
    if (!latest || latest.model.step === 0) return 'It has not tried yet. Press play.';
    // Loss only means something against the untrained start, which a restored checkpoint does not carry.
    if (classCount === null && first?.model.step !== 0) return 'Carrying on from a saved point.';
    const firstLoss = first?.test.values.dataLoss ?? 0;
    // 0 is no better than guessing and 1 is perfect, for accuracy and for loss alike.
    const score = (point: EvaluationPoint) => classCount === null
        ? firstLoss > 0 ? 1 - point.test.values.dataLoss / firstLoss : 0
        : ((point.test.values.accuracy ?? 0) - 1 / classCount) / (1 - 1 / classCount);
    const now = score(latest);
    if (classCount === null ? now >= 0.95 : (latest.test.values.accuracy ?? 0) >= 0.95) return 'Got it.';
    if (latest.model.step >= STUCK_AFTER_STEPS) {
        const since = latest.model.step - STUCK_WINDOW_STEPS;
        const earlier = evaluations.filter((point) => point.model.step <= since);
        const recent = evaluations.filter((point) => point.model.step > since);
        const best = (points: readonly EvaluationPoint[]) => points.reduce((max, point) => Math.max(max, score(point)), -Infinity);
        if (earlier.length > 0 && best(recent) - best(earlier) < 0.02) return 'Stuck. Try more neurons or other inputs.';
    }
    return now < 0.2 ? 'Just guessing.' : 'Getting warmer.';
}
