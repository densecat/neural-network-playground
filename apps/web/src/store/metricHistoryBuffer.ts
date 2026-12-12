import {
    canonicalizeJson,
    parseLiveTrainingSignal,
    parsePairedEvaluation,
} from '@nn-playground/shared';
import type {
    EvaluationPoint,
    LiveTrainingSignal,
    PairedEvaluation,
    TrainingTrendPoint,
} from '@nn-playground/shared';

export const DEFAULT_TREND_HISTORY_CAPACITY = 4_096;
export const DEFAULT_EVALUATION_HISTORY_CAPACITY = 1_024;

export interface MetricHistoryBufferOptions {
    readonly trendCapacity?: number;
    readonly evaluationCapacity?: number;
}

export interface MetricHistoryVersions {
    readonly trendVersion: number;
    readonly evaluationVersion: number;
}

export interface MetricHistorySnapshot extends MetricHistoryVersions {
    readonly trendHistory: readonly TrainingTrendPoint[];
    readonly evaluationHistory: readonly EvaluationPoint[];
}

export interface PreparedMetricHistoryReplacement {
    readonly versions: MetricHistoryVersions;
    /** Idempotent, validation-free publication of the prepared replacement. */
    commit(): void;
}

export interface PreparedMetricHistoryAppend {
    readonly versions: MetricHistoryVersions;
    readonly evaluationAppended: boolean;
    commit(): void;
}

function capacity(value: number, path: string): number {
    if (!Number.isSafeInteger(value) || value < 1 || value > 1_000_000) {
        throw new RangeError(`${path} must be a safe integer from 1 to 1000000`);
    }
    return value;
}

function nextVersion(value: number, path: string): number {
    if (value >= Number.MAX_SAFE_INTEGER) {
        throw new RangeError(`${path} exhausted its safe integer range`);
    }
    return value + 1;
}

function deepFreeze<T>(value: T): Readonly<T> {
    if (typeof value !== 'object' || value === null || Object.isFrozen(value)) {
        return value;
    }
    for (const key of Reflect.ownKeys(value)) {
        deepFreeze((value as Record<PropertyKey, unknown>)[key]);
    }
    return Object.freeze(value);
}

/** Only the immutable records are consumed. Keep one bounded series and
 * reuse its chronological view until that series actually changes. */
class MetricRing<T extends TrainingTrendPoint | EvaluationPoint> {
    private readonly slots: Array<T | undefined>;
    private start = 0;
    private count = 0;
    private cached: readonly T[] | undefined;

    constructor(private readonly capacity: number) {
        this.slots = new Array<T | undefined>(capacity);
    }

    append(point: T): T | undefined {
        const index = (this.start + this.count) % this.capacity;
        const evicted = this.slots[index];
        this.slots[index] = deepFreeze(point);
        if (this.count === this.capacity) this.start = (this.start + 1) % this.capacity;
        else this.count++;
        this.cached = undefined;
        return evicted;
    }

    read(): readonly T[] {
        if (this.cached !== undefined) return this.cached;
        const points: T[] = [];
        for (let offset = 0; offset < this.count; offset++) {
            // Only initialized slots are within the count.
            points.push(this.slots[(this.start + offset) % this.capacity]!);
        }
        this.cached = Object.freeze(points);
        return this.cached;
    }

    reset(): void {
        this.start = 0;
        this.count = 0;
        this.slots.fill(undefined);
        this.cached = undefined;
    }
}

class EvaluationHistory {
    private readonly points: MetricRing<EvaluationPoint>;
    private readonly retainedEvaluationFingerprints = new Map<number, string>();
    private highestEvaluationId = 0;

    constructor(capacity: number) {
        this.points = new MetricRing(capacity);
    }

    preflight(point: PairedEvaluation): boolean {
        const existing = this.retainedEvaluationFingerprints.get(point.evaluationId);
        if (point.evaluationId <= this.highestEvaluationId) {
            if (existing === undefined) return false;
            const fingerprint = canonicalizeJson(point);
            if (existing === fingerprint) return false;
            throw new TypeError(`conflicting evaluationId ${point.evaluationId}`);
        }
        return true;
    }

    append(point: PairedEvaluation): boolean {
        if (!this.preflight(point)) return false;
        const fingerprint = canonicalizeJson(point);
        const evicted = this.points.append(point);
        if (evicted !== undefined) {
            this.retainedEvaluationFingerprints.delete(evicted.evaluationId);
        }
        this.retainedEvaluationFingerprints.set(point.evaluationId, fingerprint);
        this.highestEvaluationId = point.evaluationId;
        return true;
    }

    read(): readonly EvaluationPoint[] {
        return this.points.read();
    }

    reset(): void {
        this.points.reset();
        this.retainedEvaluationFingerprints.clear();
        this.highestEvaluationId = 0;
    }

    getRetainedFingerprintCountForTests(): number {
        return this.retainedEvaluationFingerprints.size;
    }
}

/** Bounded client-side mirrors of the two scientific metric series. */
export class MetricHistoryBuffer {
    private trends: MetricRing<TrainingTrendPoint>;
    private evaluations: EvaluationHistory;
    private readonly trendCapacity: number;
    private readonly evaluationCapacity: number;
    private trendVersion = 0;
    private evaluationVersion = 0;
    private cachedSnapshot: MetricHistorySnapshot | undefined;

    constructor(options: MetricHistoryBufferOptions = {}) {
        this.trendCapacity = capacity(
            options.trendCapacity ?? DEFAULT_TREND_HISTORY_CAPACITY,
            'trendCapacity',
        );
        this.evaluationCapacity = capacity(
            options.evaluationCapacity ?? DEFAULT_EVALUATION_HISTORY_CAPACITY,
            'evaluationCapacity',
        );
        this.trends = new MetricRing<TrainingTrendPoint>(this.trendCapacity);
        this.evaluations = new EvaluationHistory(this.evaluationCapacity);
    }

    get versions(): MetricHistoryVersions {
        return Object.freeze({
            trendVersion: this.trendVersion,
            evaluationVersion: this.evaluationVersion,
        });
    }

    /** Narrow test seam proving replay metadata is bounded by the retained slots. */
    getRetainedEvaluationFingerprintCountForTests(): number {
        return this.evaluations.getRetainedFingerprintCountForTests();
    }

    appendTrend(point: LiveTrainingSignal): number {
        const parsed = parseLiveTrainingSignal(point);
        const version = nextVersion(this.trendVersion, 'trendVersion');
        this.trends.append(parsed);
        this.trendVersion = version;
        this.cachedSnapshot = undefined;
        return version;
    }

    appendEvaluation(point: PairedEvaluation): { readonly appended: boolean; readonly version: number } {
        const parsed = parsePairedEvaluation(point);
        if (!this.evaluations.preflight(parsed)) {
            return Object.freeze({ appended: false, version: this.evaluationVersion });
        }
        const version = nextVersion(this.evaluationVersion, 'evaluationVersion');
        this.evaluations.append(parsed);
        this.evaluationVersion = version;
        this.cachedSnapshot = undefined;
        return Object.freeze({ appended: true, version: this.evaluationVersion });
    }

    read(): MetricHistorySnapshot {
        if (this.cachedSnapshot !== undefined) return this.cachedSnapshot;
        this.cachedSnapshot = Object.freeze({
            trendHistory: this.trends.read(),
            evaluationHistory: this.evaluations.read(),
            trendVersion: this.trendVersion,
            evaluationVersion: this.evaluationVersion,
        });
        return this.cachedSnapshot;
    }

    reset(): MetricHistoryVersions {
        const trendVersion = nextVersion(this.trendVersion, 'trendVersion');
        const evaluationVersion = nextVersion(this.evaluationVersion, 'evaluationVersion');
        this.trends.reset();
        this.evaluations.reset();
        this.trendVersion = trendVersion;
        this.evaluationVersion = evaluationVersion;
        this.cachedSnapshot = undefined;
        return this.versions;
    }

    /**
     * Build an empty-generation replacement without touching the accepted
     * histories. All parsing, canonicalization, allocation, and version
     * overflow checks finish before the returned commit can publish.
     */
    prepareReplacement(
        liveSignal?: LiveTrainingSignal,
        evaluation?: PairedEvaluation,
    ): PreparedMetricHistoryReplacement {
        const baseTrendVersion = this.trendVersion;
        const baseEvaluationVersion = this.evaluationVersion;
        const replacement = new MetricHistoryBuffer({
            trendCapacity: this.trendCapacity,
            evaluationCapacity: this.evaluationCapacity,
        });
        replacement.trendVersion = nextVersion(this.trendVersion, 'trendVersion');
        replacement.evaluationVersion = nextVersion(
            this.evaluationVersion,
            'evaluationVersion',
        );
        if (evaluation !== undefined) replacement.appendEvaluation(evaluation);
        if (liveSignal !== undefined) replacement.appendTrend(liveSignal);

        const versions = replacement.versions;
        let committed = false;
        return Object.freeze({
            versions,
            commit: (): void => {
                if (committed) return;
                if (this.trendVersion !== baseTrendVersion
                    || this.evaluationVersion !== baseEvaluationVersion) {
                    throw new Error('prepared metric history replacement is stale');
                }
                this.trends = replacement.trends;
                this.evaluations = replacement.evaluations;
                this.trendVersion = replacement.trendVersion;
                this.evaluationVersion = replacement.evaluationVersion;
                this.cachedSnapshot = replacement.cachedSnapshot;
                committed = true;
            },
        });
    }

    prepareAppend(
        liveSignal?: LiveTrainingSignal,
        evaluation?: PairedEvaluation,
    ): PreparedMetricHistoryAppend {
        const baseTrendVersion = this.trendVersion;
        const baseEvaluationVersion = this.evaluationVersion;
        const parsedLive = liveSignal === undefined ? undefined : parseLiveTrainingSignal(liveSignal);
        const parsedEvaluation = evaluation === undefined
            ? undefined
            : parsePairedEvaluation(evaluation);
        const evaluationAppended = parsedEvaluation !== undefined
            && this.evaluations.preflight(parsedEvaluation);
        const trendVersion = parsedLive === undefined
            ? this.trendVersion
            : nextVersion(this.trendVersion, 'trendVersion');
        const evaluationVersion = !evaluationAppended
            ? this.evaluationVersion
            : nextVersion(this.evaluationVersion, 'evaluationVersion');
        let committed = false;
        return Object.freeze({
            versions: Object.freeze({ trendVersion, evaluationVersion }),
            evaluationAppended,
            commit: (): void => {
                if (committed) return;
                if (this.trendVersion !== baseTrendVersion
                    || this.evaluationVersion !== baseEvaluationVersion) {
                    throw new Error('prepared metric history append is stale');
                }
                if (evaluationAppended && parsedEvaluation !== undefined) {
                    this.evaluations.append(parsedEvaluation);
                    this.evaluationVersion = evaluationVersion;
                }
                if (parsedLive !== undefined) {
                    this.trends.append(parsedLive);
                    this.trendVersion = trendVersion;
                }
                this.cachedSnapshot = undefined;
                committed = true;
            },
        });
    }
}

/** Default app buffer; tests and isolated consumers may instantiate their own. */
export const metricHistoryBuffer = new MetricHistoryBuffer();
