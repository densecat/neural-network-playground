import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
    Network,
    NonFiniteNumericalError,
    PRNG,
    softmax,
} from '@nn-playground/engine';
import {
    DEFAULT_DEMAND,
    PREPARED_PRESETS,
    WORKER_PROTOCOL_VERSION,
    isWorkerEvidenceMessageV2,
    isWorkerToMainMessage,
    prepareExperimentDocument,
} from '@nn-playground/shared';
import type {
    PreparedExperimentDocumentV2,
    SchemaResult,
    WorkerEvidenceMessageV2,
    WorkerExperimentRequestV2,
    WorkerSnapshotMessage,
    SessionCheckpointV2,
} from '@nn-playground/shared';
import { createScientificTrustFixtures } from '../test/scientificTrustFixtures.ts';

const workerBootstrap = vi.hoisted(() => {
    const order: string[] = [];
    const postMessage = vi.fn(() => {
        order.push('ready');
    });
    Object.defineProperty(globalThis, 'postMessage', {
        configurable: true,
        writable: true,
        value: postMessage,
    });
    return {
        order,
        postMessage,
        expose: vi.fn(() => {
            order.push('expose');
        }),
    };
});

vi.mock('comlink', () => ({
    expose: workerBootstrap.expose,
}));

import {
    getV2AllocationCountForTests,
    setGpuInitializationForTests,
    setGpuPredictorForTests,
    setRuntimeStopConditionsForTests,
    setV2OutputOverflowForTests,
    setV2PrepareForTests,
    getV2CheckpointForTests,
    getV2CheckpointTimelineForTests,
    replaceV2CheckpointForTests,
    workerApi,
} from './training.worker.ts';

type GpuDetectionOverrides = NonNullable<Parameters<typeof setGpuInitializationForTests>[0]>;
type DetectedGpuDevice = NonNullable<Awaited<ReturnType<
    NonNullable<GpuDetectionOverrides['detect']>
>>>;

let nextRequestId = 10_000;

describe('worker bootstrap readiness', () => {
    it('installs the Comlink handler before announcing exact READY', () => {
        expect(workerBootstrap.order.slice(0, 2)).toEqual(['expose', 'ready']);
        expect(workerBootstrap.expose).toHaveBeenCalledTimes(1);
        expect(workerBootstrap.postMessage).toHaveBeenCalledWith({
            type: 'nn-playground:worker-ready',
            protocolVersion: 1,
        });
    });
});

function deferred<T>() {
    let resolve!: (value: T) => void;
    const promise = new Promise<T>((resolver) => {
        resolve = resolver;
    });
    return { promise, resolve };
}

function createDeferredGpuReadback(staleValue = 9_999) {
    const completion = deferred<void>();
    let output: Float32Array | null = null;
    let neurons: Float32Array | null = null;
    const predictor = {
        updateWeights: vi.fn(),
        predictGridInto: vi.fn((destination: Float32Array) => {
            output = destination;
            return completion.promise;
        }),
        predictGridWithNeuronsInto: vi.fn((
            outputDestination: Float32Array,
            neuronDestination: Float32Array,
        ) => {
            output = outputDestination;
            neurons = neuronDestination;
            return completion.promise;
        }),
        dispose: vi.fn(),
    };
    return {
        predictor,
        completion: completion.promise,
        release(): void {
            output?.fill(staleValue);
            neurons?.fill(staleValue);
            completion.resolve();
        },
        staleValue,
    };
}

async function flushMicrotasks(turns = 8): Promise<void> {
    for (let index = 0; index < turns; index++) await Promise.resolve();
}

function withFreshId(
    request: WorkerExperimentRequestV2,
): WorkerExperimentRequestV2 {
    return { ...request, requestId: nextRequestId++ };
}

function requestForPrepared(
    prepared: (typeof PREPARED_PRESETS)[number]['prepared'],
): WorkerExperimentRequestV2 {
    return {
        type: 'initialize-experiment',
        protocolVersion: WORKER_PROTOCOL_VERSION,
        requestId: nextRequestId++,
        document: prepared.document,
        claimedIdentities: prepared.identities,
    };
}

function createCapturingPort(transfer = false): {
    messages: unknown[];
    dispatch: (data: unknown) => void;
    port: MessagePort;
} {
    let listener: ((event: MessageEvent<unknown>) => void) | null = null;
    const messages: unknown[] = [];
    const port = {
        addEventListener: vi.fn((_type: string, callback: (event: MessageEvent<unknown>) => void) => {
            listener = callback;
        }),
        start: vi.fn(),
        postMessage: vi.fn((message: unknown, buffers: Transferable[] = []) => {
            messages.push(transfer ? structuredClone(message, { transfer: buffers }) : message);
        }),
    } as unknown as MessagePort;
    return {
        messages,
        dispatch(data: unknown): void {
            if (!listener) throw new Error('stream listener was not registered');
            listener({
                data: {
                    protocolVersion: WORKER_PROTOCOL_VERSION,
                    ...(data as Record<string, unknown>),
                },
            } as MessageEvent<unknown>);
        },
        port,
    };
}

function evidenceMessages(messages: unknown[]): WorkerEvidenceMessageV2[] {
    return messages.filter((message): message is WorkerEvidenceMessageV2 => (
        isWorkerEvidenceMessageV2(message)
    ));
}

function snapshotMessages(messages: unknown[]): WorkerSnapshotMessage[] {
    return messages.filter((message): message is WorkerSnapshotMessage => (
        typeof message === 'object'
        && message !== null
        && (message as { type?: unknown }).type === 'snapshot'
    ));
}

describe('training worker scientific-trust V2 boundary', () => {
    beforeEach(() => {
        vi.useRealTimers();
    });

    afterEach(() => {
        setGpuPredictorForTests(null);
        setGpuInitializationForTests();
        setRuntimeStopConditionsForTests();
        vi.restoreAllMocks();
        vi.unstubAllGlobals();
        vi.useRealTimers();
    });

    it('exposes no legacy model, checkpoint, arena, or inspection RPCs', () => {
        const api = workerApi as unknown as Record<string, unknown>;
        const removedMethods = [
            'initialize',
            'updateConfig',
            'step',
            'reset',
            'getCheckpointTimeline',
            'restoreCheckpoint',
            'initializeArena',
            'stepArena',
            'getTrainPoints',
            'getTestPoints',
            'getTrainPointsV2',
            'getTestPointsV2',
            'getPredictionTrace',
            'getBackpropExplanation',
            'getLossLandscapeProbe',
        ] as const;

        for (const method of removedMethods) {
            expect(api, method).not.toHaveProperty(method);
        }
    });

    it('rejects stream start before V2 initialization without publishing run zero status', async () => {
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        expect(() => workerApi.getDatasetPointsV2(1, 'dataset')).toThrow('V2 experiment is not initialized');

        capture.dispatch({
            type: 'startTraining',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            stepsPerFrame: 1,
        });
        await flushMicrotasks();

        expect(capture.messages).toContainEqual(expect.objectContaining({
            type: 'worker-error',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            generationId: null,
            code: 'runtime-failure',
            source: 'runtime',
        }));
        expect(capture.messages).not.toContainEqual(expect.objectContaining({
            type: 'status',
            runId: 0,
        }));
    });

    it('returns objective-aware V2 inspection evidence without mutating model history', async () => {
        const fixtures = await createScientificTrustFixtures();
        const initialized = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const model = initialized.evidence.latestEvaluation!.model;
        const historyBefore = workerApi.getMetricHistoryV2();
        const { dataset } = initialized.evidence.latestEvaluation!;
        const points = workerApi.getDatasetPointsV2(initialized.runId, dataset.datasetKey);
        expect(points).toMatchObject({ runId: initialized.runId, dataset });
        expect(points.trainPoints).toHaveLength(dataset.trainCount);
        expect(points.testPoints).toHaveLength(dataset.testCount);
        expect(() => workerApi.getDatasetPointsV2(initialized.runId - 1, dataset.datasetKey))
            .toThrow('dataset points request does not match the active experiment');
        expect(() => workerApi.getDatasetPointsV2(initialized.runId, 'another dataset'))
            .toThrow('dataset points request does not match the active experiment');

        const trace = await workerApi.getPredictionTraceV2({ source: 'train', index: 0 });
        expect(trace).toMatchObject({
            runId: initialized.runId,
            model,
            dataset: initialized.evidence.latestEvaluation!.dataset,
            objectiveKey: fixtures.prepared.identities.objectiveKey,
            sample: { source: 'train', index: 0 },
            trace: {
                regularizationPenalty: initialized.evidence.latestEvaluation!.objective
                    .regularizationPenalty,
            },
        });
        expect(Number.isFinite(trace.trace.sampleDataLoss)).toBe(true);

        const backprop = await workerApi.getBackpropExplanationV2();
        expect(backprop).toMatchObject({
            runId: initialized.runId,
            model,
            dataset: initialized.evidence.latestEvaluation!.dataset,
            objectiveKey: fixtures.prepared.identities.objectiveKey,
            basis: {
                kind: 'next-mini-batch',
                populationCount: initialized.evidence.latestEvaluation!.dataset.trainCount,
            },
        });
        expect(backprop.explanation.objective.totalObjective).toBeCloseTo(
            backprop.explanation.objective.dataLoss
                + backprop.explanation.objective.regularizationPenalty,
            12,
        );
        expect(Number.isFinite(backprop.explanation.gradients.totalGradientNorm)).toBe(true);

        const landscape = await workerApi.getObjectiveLandscapeV2({
            gridSize: 3,
            maxSamples: 12,
            radius: 0.1,
        });
        expect(landscape).toMatchObject({
            runId: initialized.runId,
            model,
            provenance: {
                model,
                dataset: initialized.evidence.latestEvaluation!.dataset,
                objectiveKey: fixtures.prepared.identities.objectiveKey,
                basis: {
                    kind: 'parameter-grid',
                    sampleCount: 12,
                    parameterPositions: 9,
                },
            },
            probe: {
                basis: 'training-objective',
                gridSize: 3,
                sampleCount: 12,
                parameterPositionCount: 9,
            },
        });
        expect(landscape.probe.objectives).toHaveLength(9);
        expect(Number.isFinite(landscape.probe.centerObjective)).toBe(true);
        expect(workerApi.getMetricHistoryV2()).toEqual(historyBefore);
    });

    it('rejects the removed custom prediction-trace source at the worker boundary', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const getTrace = workerApi.getPredictionTraceV2 as (request: unknown) => Promise<unknown>;

        await expect(getTrace({ source: 'custom', index: 0 })).rejects.toThrow(TypeError);
    });

    it('rejects arbitrary prediction-trace sources at the worker boundary', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const getTrace = workerApi.getPredictionTraceV2 as (request: unknown) => Promise<unknown>;

        await expect(getTrace({ source: 'validation', index: 0 })).rejects.toThrow(TypeError);
    });

    it('rejects malformed prediction-trace request shapes and indices', async () => {
        const fixtures = await createScientificTrustFixtures();
        const initialized = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const getTrace = workerApi.getPredictionTraceV2 as (request: unknown) => Promise<unknown>;
        const testCount = initialized.evidence.latestEvaluation!.dataset.testCount;

        await expect(getTrace({ source: 'train', index: 0, extra: true })).rejects.toThrow(TypeError);
        await expect(getTrace({ source: 'train', index: 0.5 })).rejects.toThrow(RangeError);
        await expect(getTrace({ source: 'train', index: -1 })).rejects.toThrow(RangeError);
        await expect(getTrace({ source: 'test', index: testCount })).rejects.toThrow(RangeError);
    });

    it('rejects accessor-backed prediction-trace requests without invoking accessors', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const getTrace = workerApi.getPredictionTraceV2 as (request: unknown) => Promise<unknown>;
        let sourceRead = false;
        const request = Object.defineProperties({}, {
            source: {
                enumerable: true,
                get: () => {
                    sourceRead = true;
                    return 'train';
                },
            },
            index: { enumerable: true, value: 0 },
        });

        await expect(getTrace(request)).rejects.toThrow(TypeError);
        expect(sourceRead).toBe(false);
    });

    it('rejects transparent Proxy prediction-trace requests before tracing the dataset', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const getTrace = workerApi.getPredictionTraceV2 as (request: unknown) => Promise<unknown>;
        const traceSpy = vi.spyOn(Network.prototype, 'tracePredictionV2');
        const request = new Proxy({ source: 'train', index: 0 }, {});

        await expect(getTrace(request)).rejects.toThrow(TypeError);
        expect(traceSpy).not.toHaveBeenCalled();
    });

    it('preserves exact train and test prediction traces', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));

        const trainTrace = await workerApi.getPredictionTraceV2({ source: 'train', index: 0 });
        const testTrace = await workerApi.getPredictionTraceV2({ source: 'test', index: 0 });

        expect(trainTrace.sample).toMatchObject({ source: 'train', index: 0 });
        expect(testTrace.sample).toMatchObject({ source: 'test', index: 0 });
    });

    it('commits a prepared experiment and returns a validated initial pair', async () => {
        const fixtures = await createScientificTrustFixtures();
        workerApi.updateDemand(DEFAULT_DEMAND);
        const result = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));

        expect(result.runId).toBeGreaterThan(0);
        expect(result.evidence.latestEvaluation).toMatchObject({
            trigger: 'initial',
            evaluationId: 1,
            model: {
                generationId: result.runId,
                revision: 0,
                step: 0,
                epoch: 0,
            },
            dataset: {
                generatorVersion: 2,
                datasetKey: fixtures.prepared.identities.datasetKey,
            },
            objectiveKey: fixtures.prepared.identities.objectiveKey,
        });
        expect(result.evidence.latestEvaluation?.train.basis.sampleCount).toBe(
            result.evidence.latestEvaluation?.dataset.trainCount,
        );
        expect(result.evidence.latestEvaluation?.test.basis.sampleCount).toBe(
            result.evidence.latestEvaluation?.dataset.testCount,
        );
        const pair = result.evidence.latestEvaluation!;
        const predictionBasis = {
            kind: 'prediction-grid',
            pointCount: result.snapshot.gridSize * result.snapshot.gridSize,
            domain: [-1, 1, -1, 1],
        } as const;
        expect(result.snapshot.outputGrid).toHaveLength(predictionBasis.pointCount);
        expect(result.snapshot.neuronGrids).toBeInstanceOf(Float32Array);
        expect(result.artifacts?.decisionBoundary).toEqual({
            model: pair.model,
            dataset: pair.dataset,
            objectiveKey: pair.objectiveKey,
            basis: predictionBasis,
        });
        expect(result.artifacts?.neuronGrids).toEqual({
            model: pair.model,
            dataset: pair.dataset,
            objectiveKey: pair.objectiveKey,
            basis: predictionBasis,
        });
        expect(isWorkerEvidenceMessageV2(result.evidence)).toBe(true);
        expect(isWorkerToMainMessage(result.evidence)).toBe(true);
    });

    it('seeds exactly one metadata-only step-zero checkpoint from the initial pair', async () => {
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);

        const result = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const timeline = getV2CheckpointTimelineForTests();

        expect(result.evidence.latestEvaluation).toMatchObject({
            evaluationId: 1,
            trigger: 'initial',
        });
        expect(result.checkpointTimeline).toEqual(timeline);
        expect(timeline.checkpoints).toHaveLength(1);
        expect(timeline.checkpoints[0]).toMatchObject({
            id: 1, step: 0, epoch: 0,
            trajectoryGuarantee: 'same-recipe-training-trajectory',
        });
        expect(evidenceMessages(capture.messages).filter(
            (message) => message.latestEvaluation?.trigger === 'checkpoint',
        )).toEqual([]);
        expect(JSON.stringify(timeline)).not.toMatch(/weights|biases|optimizer|cursor/i);
    });

    it('keeps explicit capture immediate and automatic capture on the 50-step cadence', async () => {
        const fixtures = await createScientificTrustFixtures();
        const initialized = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const explicit = await workerApi.captureCheckpointV2({
            type: 'capture-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
        });

        expect(explicit.runId).toBe(initialized.runId);
        expect(explicit.evidence.latestEvaluation).toMatchObject({
            trigger: 'checkpoint',
            model: { generationId: initialized.runId, step: 0 },
        });
        expect(explicit.checkpointTimeline.checkpoints).toHaveLength(2);

        for (let index = 0; index < 4; index++) await workerApi.stepExperimentV2(10);
        await workerApi.stepExperimentV2(9);

        let timeline = getV2CheckpointTimelineForTests();
        expect(timeline.checkpoints).toHaveLength(2);
        expect(timeline.checkpoints.at(-1)?.step).toBe(0);

        await workerApi.stepExperimentV2(1);

        timeline = getV2CheckpointTimelineForTests();
        expect(timeline.checkpoints).toHaveLength(3);
        expect(timeline.checkpoints.at(-1)?.step).toBe(50);
        expect(workerApi.getMetricHistoryV2().evaluationHistory.filter(
            (evaluation) => evaluation.model.step === 50,
        ).map(({ trigger }) => trigger)).toEqual(['cadence', 'manual-step']);
        expect(getV2CheckpointForTests(timeline.liveCheckpointId!).evaluation)
            .toMatchObject({ trigger: 'checkpoint', model: { step: 50 } });
    });

    it('publishes the authoritative checkpoint ring when pause retires a stale UI selection', async () => {
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const staleTimeline = getV2CheckpointTimelineForTests();
        const staleCheckpointId = staleTimeline.checkpoints[0]!.id;

        for (let index = 0; index < 9; index++) {
            await workerApi.captureCheckpointV2({
                type: 'capture-checkpoint',
                protocolVersion: WORKER_PROTOCOL_VERSION,
                requestId: nextRequestId++,
            });
        }
        const authoritativeTimeline = getV2CheckpointTimelineForTests();
        expect(authoritativeTimeline.checkpoints.map(({ id }) => id)).not.toContain(staleCheckpointId);

        capture.messages.length = 0;
        capture.dispatch({ type: 'stopTraining', protocolVersion: WORKER_PROTOCOL_VERSION });
        await flushMicrotasks();

        expect(capture.messages).toContainEqual(expect.objectContaining({
            type: 'status',
            status: 'paused',
            checkpointTimeline: authoritativeTimeline,
        }));
    });

    it('leaves explicit checkpoint evidence atomic when envelope validation fails', async () => {
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        capture.messages.length = 0;
        const historyBefore = workerApi.getMetricHistoryV2();
        const timelineBefore = getV2CheckpointTimelineForTests();
        const captureSessionState = Network.prototype.captureSessionState;
        vi.spyOn(Network.prototype, 'captureSessionState').mockImplementationOnce(function (
            this: Network,
            ...args: Parameters<Network['captureSessionState']>
        ) {
            const session = captureSessionState.apply(this, args);
            Object.defineProperty(session.network.layers[0].weights, 'unexpected', {
                configurable: true,
                value: true,
            });
            return session;
        });

        await expect(workerApi.captureCheckpointV2({
            type: 'capture-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
        })).rejects.toThrow(/dense|own|extra/i);

        expect(workerApi.getMetricHistoryV2()).toEqual(historyBefore);
        expect(getV2CheckpointTimelineForTests()).toEqual(timelineBefore);
        expect(evidenceMessages(capture.messages)).toEqual([]);

        const recovered = await workerApi.captureCheckpointV2({
            type: 'capture-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
        });
        expect(recovered.evidence.latestEvaluation).toMatchObject({
            evaluationId: 2,
            trigger: 'checkpoint',
        });
        expect(recovered.checkpointTimeline.checkpoints).toHaveLength(2);
    });

    it('keeps a failed cadence checkpoint capture out of paired history and continues the FIFO', async () => {
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        capture.messages.length = 0;

        for (let index = 0; index < 4; index++) await workerApi.stepExperimentV2(10);
        await workerApi.stepExperimentV2(5);
        const beforeCadence = workerApi.getMetricHistoryV2();
        const nextEvaluationId = beforeCadence.evaluationHistory.at(-1)!.evaluationId + 1;
        const timelineBeforeCadence = getV2CheckpointTimelineForTests();
        capture.messages.length = 0;
        vi.spyOn(Network.prototype, 'captureSessionState').mockImplementationOnce(() => {
            throw new Error('periodic capture failed');
        });

        await expect(workerApi.stepExperimentV2(5)).rejects.toThrow('periodic capture failed');

        expect(workerApi.getMetricHistoryV2().trendHistory).toHaveLength(50);
        expect(workerApi.getMetricHistoryV2().evaluationHistory)
            .toEqual(beforeCadence.evaluationHistory);
        expect(getV2CheckpointTimelineForTests()).toEqual(timelineBeforeCadence);
        expect(evidenceMessages(capture.messages)).toEqual([]);

        const recovered = await workerApi.captureCheckpointV2({
            type: 'capture-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
        });
        expect(recovered.evidence.latestEvaluation).toMatchObject({
            evaluationId: nextEvaluationId,
            trigger: 'checkpoint',
            model: { step: 50 },
        });
    });

    it('retries pending step-50 cadence and checkpoint before the next ordinary train step', async () => {
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        for (let index = 0; index < 4; index++) await workerApi.stepExperimentV2(10);
        await workerApi.stepExperimentV2(5);
        const before = workerApi.getMetricHistoryV2();
        const timelineBefore = getV2CheckpointTimelineForTests();
        const nextEvaluationId = before.evaluationHistory.at(-1)!.evaluationId + 1;
        capture.messages.length = 0;
        vi.spyOn(Network.prototype, 'captureSessionState').mockImplementationOnce(() => {
            throw new Error('step-50 capture failed');
        });

        await expect(workerApi.stepExperimentV2(5)).rejects.toThrow('step-50 capture failed');

        const failed = workerApi.getMetricHistoryV2();
        expect(failed.trendHistory).toHaveLength(before.trendHistory.length + 5);
        expect(failed.evaluationHistory).toEqual(before.evaluationHistory);
        expect(getV2CheckpointTimelineForTests()).toEqual(timelineBefore);
        expect(evidenceMessages(capture.messages)).toEqual([]);

        capture.messages.length = 0;
        const trainSpy = vi.spyOn(Network.prototype, 'trainBatchIndexedV2');
        const recovered = await workerApi.stepExperimentV2(1);
        const history = workerApi.getMetricHistoryV2();
        const recoveredEvaluations = history.evaluationHistory.slice(-2);
        expect(recoveredEvaluations.map(({ evaluationId, trigger, model }) => ({
            evaluationId,
            trigger,
            step: model.step,
        }))).toEqual([
            { evaluationId: nextEvaluationId, trigger: 'cadence', step: 50 },
            { evaluationId: nextEvaluationId + 1, trigger: 'manual-step', step: 51 },
        ]);
        expect(evidenceMessages(capture.messages).map(
            (message) => message.latestEvaluation?.trigger,
        )).toEqual(['cadence', 'manual-step']);
        expect(recovered.evidence.liveSignal?.model).toEqual(
            recovered.evidence.latestEvaluation?.model,
        );
        expect(recovered.snapshot).toMatchObject({
            step: 51,
            epoch: recovered.evidence.latestEvaluation?.model.epoch,
        });
        expect(history.trendHistory.at(-1)).toEqual(recovered.evidence.liveSignal);

        const retriedCheckpointId = recovered.checkpointTimeline.liveCheckpointId!;
        const retriedCheckpoint = getV2CheckpointForTests(retriedCheckpointId);
        expect(retriedCheckpoint.evaluation).toMatchObject({
            evaluationId: nextEvaluationId,
            trigger: 'checkpoint',
            model: { step: 50 },
        });
        expect(trainSpy).toHaveBeenCalledTimes(1);
        expect(trainSpy.mock.calls[0]?.[3]).toBe(retriedCheckpoint.cursor.batchStart);

        const current = await workerApi.captureCheckpointV2({
            type: 'capture-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
        });
        const currentCheckpoint = getV2CheckpointForTests(
            current.checkpointTimeline.liveCheckpointId!,
        );
        expect(currentCheckpoint.model).toEqual(recovered.evidence.latestEvaluation?.model);
        expect(currentCheckpoint.cursor).toMatchObject({
            epoch: recovered.evidence.latestEvaluation?.model.epoch,
            batchStart: trainSpy.mock.calls[0]?.[4],
        });
    });

    it('repeated pending checkpoint retry failure leaves model and cursor unmodified', async () => {
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        for (let index = 0; index < 4; index++) await workerApi.stepExperimentV2(10);
        await workerApi.stepExperimentV2(5);
        const captureStateSpy = vi.spyOn(Network.prototype, 'captureSessionState');
        captureStateSpy.mockImplementationOnce(() => {
            throw new Error('initial step-50 capture failed');
        });
        await expect(workerApi.stepExperimentV2(5)).rejects.toThrow(
            'initial step-50 capture failed',
        );
        const historyAfterInitialFailure = workerApi.getMetricHistoryV2();
        const timelineAfterInitialFailure = getV2CheckpointTimelineForTests();
        capture.messages.length = 0;
        captureStateSpy.mockImplementationOnce(() => {
            throw new Error('retry step-50 capture failed');
        });
        const trainSpy = vi.spyOn(Network.prototype, 'trainBatchIndexedV2');

        await expect(workerApi.stepExperimentV2(1)).rejects.toThrow(
            'retry step-50 capture failed',
        );

        expect(trainSpy).not.toHaveBeenCalled();
        expect(workerApi.getMetricHistoryV2()).toEqual(historyAfterInitialFailure);
        expect(getV2CheckpointTimelineForTests()).toEqual(timelineAfterInitialFailure);
        expect(evidenceMessages(capture.messages)).toEqual([]);

        const recovered = await workerApi.stepExperimentV2(1);
        expect(trainSpy).toHaveBeenCalledTimes(1);
        expect(trainSpy.mock.calls[0]?.[3]).toBe(50);
        expect(recovered.evidence.liveSignal?.model).toMatchObject({ step: 51 });
        expect(recovered.evidence.latestEvaluation?.model).toEqual(
            recovered.evidence.liveSignal?.model,
        );
    });

    it('prepares one cadence-backed checkpoint before publishing its reused pair', async () => {
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        for (let index = 0; index < 4; index++) await workerApi.stepExperimentV2(10);
        await workerApi.stepExperimentV2(5);
        const historyBefore = workerApi.getMetricHistoryV2();
        const timelineBefore = getV2CheckpointTimelineForTests();
        capture.messages.length = 0;
        const captureSessionState = Network.prototype.captureSessionState;
        let observedPreparedCheckpoint = false;
        vi.spyOn(Network.prototype, 'captureSessionState').mockImplementationOnce(function (
            this: Network,
            ...args: Parameters<Network['captureSessionState']>
        ) {
            observedPreparedCheckpoint = true;
            expect(workerApi.getMetricHistoryV2().evaluationHistory).toEqual(
                historyBefore.evaluationHistory,
            );
            expect(getV2CheckpointTimelineForTests()).toEqual(timelineBefore);
            expect(evidenceMessages(capture.messages)).toEqual([]);
            return captureSessionState.apply(this, args);
        });

        const completed = await workerApi.stepExperimentV2(5);

        expect(observedPreparedCheckpoint).toBe(true);
        expect(completed.evidence.latestEvaluation).toMatchObject({
            trigger: 'manual-step',
            model: { step: 50 },
        });
        expect(evidenceMessages(capture.messages).map(
            (message) => message.latestEvaluation?.trigger,
        )).toEqual(['cadence', 'manual-step']);
        const cadence = workerApi.getMetricHistoryV2().evaluationHistory.find(
            (evaluation) => evaluation.model.step === 50 && evaluation.trigger === 'cadence',
        )!;
        expect(getV2CheckpointForTests(
            getV2CheckpointTimelineForTests().liveCheckpointId!,
        ).evaluation).toEqual({ ...cadence, trigger: 'checkpoint' });
    });

    it('restores captured parameters, optimizer, cursor, and history in the same generation', async () => {
        const fixtures = await createScientificTrustFixtures();
        const initialized = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        await workerApi.stepExperimentV2(1);
        const captured = await workerApi.captureCheckpointV2({
            type: 'capture-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
        });
        const checkpointId = captured.checkpointTimeline.liveCheckpointId!;
        const privateCheckpoint = getV2CheckpointForTests(checkpointId);
        await workerApi.stepExperimentV2(2);

        const restored = await workerApi.restoreCheckpointV2({
            type: 'restore-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
            checkpointId,
        });

        expect(restored.runId).toBe(initialized.runId);
        expect(restored.evidence.liveSignal).toBeUndefined();
        expect(restored.evidence.latestEvaluation).toMatchObject({
            trigger: 'restore',
            model: {
                generationId: initialized.runId,
                revision: 4,
                step: privateCheckpoint.model.step,
                epoch: privateCheckpoint.cursor.epoch,
            },
        });
        expect(restored.snapshot.weights).toEqual(captured.snapshot.weights);
        expect(restored.snapshot.biases).toEqual(captured.snapshot.biases);
        expect(restored.checkpointTimeline.restoredCheckpointId).toBe(checkpointId);
        expect(workerApi.getMetricHistoryV2().trendHistory).toEqual([]);
        expect(workerApi.getMetricHistoryV2().evaluationHistory).toEqual([
            restored.evidence.latestEvaluation,
        ]);

        const trainSpy = vi.spyOn(Network.prototype, 'trainBatchIndexedV2');
        await workerApi.stepExperimentV2(1);
        const call = trainSpy.mock.calls.at(-1)!;
        expect(Array.from(call[2])).toEqual(Array.from(privateCheckpoint.cursor.shuffledIndices));
        expect(call[3]).toBe(privateCheckpoint.cursor.batchStart);
    });

    it('prepares a private checkpoint on one candidate before atomically replacing live state', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        await workerApi.stepExperimentV2(2);
        const baselineCapture = await workerApi.captureCheckpointV2({
            type: 'capture-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
        });
        const baselineId = baselineCapture.checkpointTimeline.liveCheckpointId!;
        const baseline = getV2CheckpointForTests(baselineId);

        const malformed = { ...getV2CheckpointForTests(1), extra: true };
        replaceV2CheckpointForTests(1, malformed);
        const timelineBeforeMalformed = getV2CheckpointTimelineForTests();
        await expect(workerApi.restoreCheckpointV2({
            type: 'restore-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
            checkpointId: 1,
        })).rejects.toThrow(/exactly/i);
        expect(getV2CheckpointTimelineForTests()).toEqual(timelineBeforeMalformed);

        const overflowing = structuredClone(baseline);
        overflowing.network.layers.forEach((layer) => layer.weights.fill(Number.MAX_VALUE));
        replaceV2CheckpointForTests(baselineId, overflowing);
        const timelineBeforeOverflow = getV2CheckpointTimelineForTests();
        await expect(workerApi.restoreCheckpointV2({
            type: 'restore-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
            checkpointId: baselineId,
        })).rejects.toThrow();
        expect(getV2CheckpointTimelineForTests()).toEqual(timelineBeforeOverflow);

        replaceV2CheckpointForTests(baselineId, baseline);
        const evaluateObjective = Network.prototype.evaluateObjective;
        const evaluatedNetworks = new Set<Network>();
        const evaluateTrain = vi.spyOn(Network.prototype, 'evaluateObjective').mockImplementation(function (
            this: Network,
            ...args: Parameters<Network['evaluateObjective']>
        ) {
            evaluatedNetworks.add(this);
            if (evaluatedNetworks.size > 1) {
                throw new Error('restore evaluated a second network after preparation');
            }
            return evaluateObjective.apply(this, args);
        });
        const restored = await workerApi.restoreCheckpointV2({
            type: 'restore-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
            checkpointId: baselineId,
        });
        expect(evaluatedNetworks.size).toBe(1);
        expect(evaluateTrain).toHaveBeenCalledTimes(1);
        expect(restored.evidence.latestEvaluation?.trigger).toBe('restore');
        expect(restored.checkpointTimeline.restoredCheckpointId).toBe(baselineId);

        const afterCapture = await workerApi.captureCheckpointV2({
            type: 'capture-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
        });
        const after = getV2CheckpointForTests(afterCapture.checkpointTimeline.liveCheckpointId!);
        expect(after.network).toEqual(baseline.network);
        expect(after.optimizer).toEqual(baseline.optimizer);
        expect(after.cursor).toEqual(baseline.cursor);
        expect(after.model).toEqual(restored.evidence.latestEvaluation?.model);
    });

    it('rejects a restore when its detached candidate mutates during evaluation', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const historyBefore = workerApi.getMetricHistoryV2();
        const timelineBefore = getV2CheckpointTimelineForTests();
        const evaluateObjective = Network.prototype.evaluateObjective;
        let mutatedCandidate = false;
        vi.spyOn(Network.prototype, 'evaluateObjective').mockImplementation(function (
            this: Network,
            ...args: Parameters<Network['evaluateObjective']>
        ) {
            const objective = evaluateObjective.apply(this, args);
            if (!mutatedCandidate) {
                mutatedCandidate = true;
                this.setBias(0, 0, this.getBias(0, 0));
            }
            return objective;
        });

        await expect(workerApi.restoreCheckpointV2({
            type: 'restore-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
            checkpointId: 1,
        })).rejects.toThrow(/changed during evaluation/i);
        expect(mutatedCandidate).toBe(true);
        expect(workerApi.getMetricHistoryV2()).toEqual(historyBefore);
        expect(getV2CheckpointTimelineForTests()).toEqual(timelineBefore);
    });

    it('rejects finite checkpoint parameters that disagree with captured evaluation values', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const forged = getV2CheckpointForTests(1);
        forged.network.layers[0].weights[0] += 0.5;
        replaceV2CheckpointForTests(1, forged);
        const historyBefore = workerApi.getMetricHistoryV2();
        const timelineBefore = getV2CheckpointTimelineForTests();

        await expect(workerApi.restoreCheckpointV2({
            type: 'restore-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
            checkpointId: 1,
        })).rejects.toThrow(/evaluation.*parameters|parameters.*evaluation/i);
        expect(workerApi.getMetricHistoryV2()).toEqual(historyBefore);
        expect(getV2CheckpointTimelineForTests()).toEqual(timelineBefore);
    });

    it('captures the natural epoch-boundary sentinel and refuses preview without mutation', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        await workerApi.stepExperimentV2(10);
        const shuffleSpy = vi.spyOn(PRNG.prototype, 'shuffle');
        const previewSpy = vi.spyOn(Network.prototype, 'explainBackpropStepV2');

        await workerApi.stepExperimentV2(5);
        const completed = await workerApi.captureCheckpointV2({
            type: 'capture-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
        });
        const checkpointId = completed.checkpointTimeline.liveCheckpointId!;
        const boundary = getV2CheckpointForTests(checkpointId);

        expect(boundary.model).toMatchObject({ step: 15, epoch: 1 });
        expect(boundary.evaluation.model).toEqual(boundary.model);
        expect(boundary.cursor.epoch).toBe(1);
        expect(boundary.cursor.batchStart).toBe(boundary.evaluation.dataset.trainCount);
        expect(shuffleSpy).not.toHaveBeenCalled();
        await expect(workerApi.getBackpropExplanationV2()).rejects.toThrow(/epoch shuffle boundary/i);
        expect(previewSpy).not.toHaveBeenCalled();
        expect(shuffleSpy).not.toHaveBeenCalled();
        expect(getV2CheckpointForTests(checkpointId)).toEqual(boundary);
    });

    it('restores a natural boundary and shuffles once without double-incrementing epoch', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        await workerApi.stepExperimentV2(10);
        await workerApi.stepExperimentV2(5);
        const completed = await workerApi.captureCheckpointV2({
            type: 'capture-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
        });
        const checkpointId = completed.checkpointTimeline.liveCheckpointId!;
        const boundary = getV2CheckpointForTests(checkpointId);
        expect(boundary.cursor.batchStart).toBe(boundary.evaluation.dataset.trainCount);
        const revisionBeforeRestore = completed.evidence.latestEvaluation!.model.revision;

        const restored = await workerApi.restoreCheckpointV2({
            type: 'restore-checkpoint',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
            checkpointId,
        });
        expect(restored.evidence.latestEvaluation?.model).toMatchObject({
            revision: revisionBeforeRestore + 1,
            step: 15,
            epoch: 1,
        });

        const shuffleSpy = vi.spyOn(PRNG.prototype, 'shuffle');
        const trainSpy = vi.spyOn(Network.prototype, 'trainBatchIndexedV2');
        const stepped = await workerApi.stepExperimentV2(1);
        expect(shuffleSpy).toHaveBeenCalledTimes(1);
        expect(trainSpy.mock.calls.at(-1)?.[3]).toBe(0);
        expect(stepped.evidence.liveSignal?.model.epoch).toBe(1);
    });

    it.each([15, 16])('replays the same scheduled Adam batches after branching from step %i', async (sourceStep) => {
        const { prepared: { document } } = await createScientificTrustFixtures();
        const configured = await prepareExperimentDocument({
            ...document,
            recipe: {
                ...document.recipe,
                data: { ...document.recipe.data, sampleCount: 305 },
                training: {
                    ...document.recipe.training,
                    schedule: { kind: 'step', interval: 5, gamma: 0.8 },
                    optimizer: { kind: 'adam', beta1: 0.9, beta2: 0.999, epsilon: 1e-8 },
                },
            },
        });
        if (!configured.ok) throw new Error(JSON.stringify(configured.issues));
        await workerApi.initializeExperimentV2(requestForPrepared(configured.value));

        const capture = () => workerApi.captureCheckpointV2({
            type: 'capture-checkpoint', protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++,
        });
        await workerApi.stepExperimentV2(10);
        await workerApi.stepExperimentV2(sourceStep - 10);
        const checkpointId = (await capture()).checkpointTimeline.liveCheckpointId!;
        const source = getV2CheckpointForTests(checkpointId);
        expect(source).toMatchObject({ schemaVersion: 3, model: { step: sourceStep } });

        const train = Network.prototype.trainBatchIndexedV2;
        let batches: Array<{ indices: number[]; dataLoss: number }> = [];
        vi.spyOn(Network.prototype, 'trainBatchIndexedV2').mockImplementation(function (
            this: Network,
            ...args: Parameters<Network['trainBatchIndexedV2']>
        ) {
            const [, , indices, start, end] = args;
            const result = train.apply(this, args);
            batches.push({
                indices: Array.from(indices).slice(start, end),
                dataLoss: result.postUpdateDataLoss,
            });
            return result;
        });
        await workerApi.stepExperimentV2(10);
        await workerApi.stepExperimentV2(9);
        const expectedBatches = batches;
        expect(expectedBatches).toHaveLength(19);
        expect(expectedBatches.some(({ indices }) => indices.length === 2)).toBe(true);

        const branched = await workerApi.branchCheckpointV2({
            type: 'branch-checkpoint', protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++, checkpointId,
        });
        const { branch, restoredCheckpointId } = branched.checkpointTimeline;
        expect(branch?.sourceCheckpointId).toBe(checkpointId);
        expect(restoredCheckpointId).toBeNull();
        const originalId = branch!.previousCheckpointId;
        const original = getV2CheckpointForTests(originalId);
        expect(original.model.step).toBe(sourceStep + 19);
        expect(original.optimizer.kind).toBe('adam');
        expect(branched.snapshot.step).toBe(sourceStep);

        batches = [];
        await workerApi.stepExperimentV2(10);
        await workerApi.stepExperimentV2(9);
        const replay = getV2CheckpointForTests((await capture()).checkpointTimeline.liveCheckpointId!);
        expect(batches).toEqual(expectedBatches);
        expect(replay.network).toEqual(original.network);
        expect(replay.optimizer).toEqual(original.optimizer);
        expect(replay.cursor).toEqual(original.cursor);
        expect(replay.evaluation.train).toEqual(original.evaluation.train);
        expect(replay.evaluation.test).toEqual(original.evaluation.test);
        expect(getV2CheckpointForTests(originalId)).toEqual(original);

        const restored = await workerApi.restoreCheckpointV2({
            type: 'restore-checkpoint', protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++, checkpointId: originalId,
        });
        expect(restored.checkpointTimeline).toMatchObject({ restoredCheckpointId: originalId });
        expect(restored.checkpointTimeline.branch).toBeUndefined();
        expect(restored.snapshot.step).toBe(original.model.step);
    });

    it('restores legacy V2 checkpoints while requiring V3 for reproducible branches', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const saved = getV2CheckpointForTests(1);
        const { epoch, batchStart, shuffledIndices } = saved.cursor;
        const legacy: SessionCheckpointV2 = {
            ...saved,
            schemaVersion: 2,
            cursor: { epoch, batchStart, shuffledIndices },
            trajectoryGuarantee: 'parameters-and-optimizer-only',
        };
        replaceV2CheckpointForTests(1, legacy);
        await workerApi.stepExperimentV2(1);
        const before = getV2CheckpointTimelineForTests();
        await expect(workerApi.branchCheckpointV2({
            type: 'branch-checkpoint', protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++, checkpointId: 1,
        })).rejects.toThrow(/requires a checkpoint with saved shuffle state/i);
        expect(getV2CheckpointTimelineForTests()).toEqual(before);
        const restored = await workerApi.restoreCheckpointV2({
            type: 'restore-checkpoint', protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++, checkpointId: 1,
        });
        expect(restored.snapshot.step).toBe(0);
        expect(restored.checkpointTimeline.restoredCheckpointId).toBe(1);
    });

    it('compares different step budgets from one source and stops each at the exact limit', async () => {
        vi.useFakeTimers();
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        await workerApi.stepExperimentV2(1);

        const startBranch = (trainingSteps: number) => workerApi.branchCheckpointV2({
            type: 'branch-checkpoint', protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++, checkpointId: 1, trainingSteps,
        });
        const finishBranch = async (targetStep: number) => {
            const start = capture.messages.length;
            capture.dispatch({ type: 'startTraining', stepsPerFrame: 50 });
            await flushMicrotasks();
            await vi.advanceTimersByTimeAsync(100);
            const messages = capture.messages.slice(start);
            const status = messages.findIndex((message) => (
                (message as { pauseReason?: string }).pauseReason === 'max-steps'
            ));
            expect(status).toBeGreaterThan(0);
            expect(snapshotMessages(messages.slice(0, status)).at(-1)?.model?.step).toBe(targetStep);
            const history = workerApi.getMetricHistoryV2();
            expect(history.trendHistory).toHaveLength(targetStep);
            expect(history.evaluationHistory.at(-1)?.model.step).toBe(targetStep);
        };

        const first = await startBranch(3);
        expect(first.checkpointTimeline.branch).toMatchObject({ sourceCheckpointId: 1, targetStep: 3 });
        const originalId = first.checkpointTimeline.branch!.previousCheckpointId;
        await finishBranch(3);
        const firstTrend = workerApi.getMetricHistoryV2().trendHistory.map((point) => point.dataLoss);

        const second = await startBranch(7);
        expect(second.checkpointTimeline.branch).toMatchObject({ sourceCheckpointId: 1, targetStep: 7 });
        expect(getV2CheckpointForTests(second.checkpointTimeline.branch!.previousCheckpointId).model.step).toBe(3);
        await workerApi.stepExperimentV2(2);
        await finishBranch(7);
        expect(workerApi.getMetricHistoryV2().trendHistory.slice(0, 3).map((point) => point.dataLoss)).toEqual(firstTrend);
        expect((await workerApi.stepExperimentV2(10)).snapshot.step).toBe(7);
        expect(getV2CheckpointForTests(originalId).model.step).toBe(1);
    });

    it.each([3, 50])('publishes matching Play and Step evidence and retains one branch endpoint at step %i', async (targetStep) => {
        vi.useFakeTimers();
        vi.stubGlobal('crossOriginIsolated', false);
        const fixtures = await createScientificTrustFixtures();
        const branchRequest = () => ({
            type: 'branch-checkpoint', protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++, checkpointId: 1, trainingSteps: targetStep,
        });
        const start = async () => {
            await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
            workerApi.updateDemand({
                ...DEFAULT_DEMAND,
                needActivationHistograms: true,
                gridInterval: 20,
                activationHistogramInterval: 20,
            });
            await workerApi.stepExperimentV2(1);
            return workerApi.branchCheckpointV2(branchRequest());
        };

        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await start();
        const firstPlayMessage = capture.messages.length;
        capture.dispatch({ type: 'startTraining', stepsPerFrame: 1 });
        await flushMicrotasks();
        await vi.advanceTimersByTimeAsync(1000);
        const playMessages = capture.messages.slice(firstPlayMessage);
        const finalFrame = snapshotMessages(playMessages).at(-1)!;
        const playEvaluation = evidenceMessages(playMessages).flatMap((message) => (
            message.latestEvaluation ? [message.latestEvaluation] : []
        )).at(-1)!;
        expect(finalFrame.model.step).toBe(targetStep);
        expect(playEvaluation.model).toEqual(finalFrame.model);
        expect(finalFrame.checkpointTimeline.checkpoints.filter((point) => point.step === targetStep)).toHaveLength(1);

        const branched = await start();
        // Consume one direct snapshot before finishing so artifact cadence
        // would skip the final model without the endpoint refresh.
        for (let remaining = targetStep - 1; remaining > 0; remaining -= 10) {
            await workerApi.stepExperimentV2(Math.min(10, remaining));
        }
        const stepped = await workerApi.stepExperimentV2(1);
        expect(stepped.snapshot.step).toBe(targetStep);
        expect(stepped.snapshot.outputGrid).toHaveLength(stepped.snapshot.gridSize ** 2);
        expect(stepped.snapshot.outputGrid).toEqual(finalFrame.outputGrid);
        expect(stepped.snapshot.neuronGrids).toEqual(finalFrame.neuronGrids);
        expect(stepped.snapshot.activationHistograms?.bins).toEqual(finalFrame.activationHistogramBins);
        expect(stepped.evidence.latestEvaluation?.train).toEqual(playEvaluation.train);
        expect(stepped.evidence.latestEvaluation?.test).toEqual(playEvaluation.test);
        expect(stepped.evidence.latestEvaluation?.objective).toEqual(playEvaluation.objective);
        expect(finalFrame.artifacts?.activationHistogram?.model).toEqual(finalFrame.model);
        expect(stepped.artifacts?.activationHistogram?.model).toEqual(stepped.evidence.latestEvaluation?.model);
        const endpoints = stepped.checkpointTimeline.checkpoints.filter((point) => point.step === targetStep);
        expect(endpoints).toHaveLength(1);
        const endpointId = endpoints[0]!.id;
        expect(stepped.checkpointTimeline.liveCheckpointId).toBe(endpointId);

        const restored = await workerApi.restoreCheckpointV2({
            type: 'restore-checkpoint', protocolVersion: WORKER_PROTOCOL_VERSION,
            requestId: nextRequestId++, checkpointId: branched.checkpointTimeline.branch!.previousCheckpointId,
        });
        expect(restored.snapshot.step).toBe(1);
        expect(restored.checkpointTimeline.checkpoints).toContainEqual(endpoints[0]);
        expect(getV2CheckpointForTests(endpointId).model.step).toBe(targetStep);
    });

    it.each(['recipe', 'datasetKey', 'objectiveKey'] as const)(
        'rejects forged %s evidence before V2 allocation or current-run mutation',
        async (kind) => {
            const fixtures = await createScientificTrustFixtures();
            const current = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
            const beforeAllocations = getV2AllocationCountForTests();
            const forged = withFreshId(fixtures.forged[kind]);

            await expect(workerApi.initializeExperimentV2(forged)).rejects.toMatchObject({
                name: 'ExperimentTransactionError',
            });

            expect(getV2AllocationCountForTests()).toBe(beforeAllocations);
            expect(workerApi.getMetricHistoryV2().evaluationHistory[0]?.model.generationId)
                .toBe(current.runId);
        },
    );

    it.each([
        ['canonicalRecipeKey', 'not-the-canonical-recipe'],
        ['recipeFingerprint', `r2.1.${'A'.repeat(43)}`],
    ] as const)(
        'rejects a forged %s before allocation',
        async (key, forgedValue) => {
            const fixtures = await createScientificTrustFixtures();
            const beforeAllocations = getV2AllocationCountForTests();
            const forged = withFreshId({
                ...fixtures.request,
                claimedIdentities: {
                    ...fixtures.request.claimedIdentities,
                    [key]: forgedValue,
                },
            });

            await expect(workerApi.initializeExperimentV2(forged)).rejects.toMatchObject({
                name: 'ExperimentTransactionError',
            });
            expect(getV2AllocationCountForTests()).toBe(beforeAllocations);
        },
    );

    it('rejects a stale request without replacing the active generation', async () => {
        const fixtures = await createScientificTrustFixtures();
        const request = withFreshId(fixtures.request);
        const current = await workerApi.initializeExperimentV2(request);
        const beforeAllocations = getV2AllocationCountForTests();

        await expect(workerApi.initializeExperimentV2(request)).rejects.toMatchObject({
            code: 'stale-request',
            requestId: request.requestId,
        });
        expect(getV2AllocationCountForTests()).toBe(beforeAllocations);
        expect(workerApi.getMetricHistoryV2().evaluationHistory.at(-1)?.model.generationId)
            .toBe(current.runId);
    });

    it('records every live batch and consumes the step-50 cadence inside one burst', async () => {
        vi.useFakeTimers();
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));

        capture.dispatch({ type: 'startTraining', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 49 });
        await flushMicrotasks();
        await vi.advanceTimersByTimeAsync(20);

        let history = workerApi.getMetricHistoryV2();
        expect(history.trendHistory).toHaveLength(49);
        expect(history.evaluationHistory.map((point) => point.trigger)).toEqual(['initial']);
        expect(getV2CheckpointTimelineForTests().checkpoints).toHaveLength(1);

        capture.dispatch({ type: 'updateSpeed', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 1 });
        const delivered = snapshotMessages(capture.messages).at(-1)!;
        capture.dispatch({ type: 'frameAck', runId: delivered.runId, snapshotId: delivered.snapshotId });
        await vi.advanceTimersByTimeAsync(20);

        history = workerApi.getMetricHistoryV2();
        expect(history.trendHistory).toHaveLength(50);
        expect(history.evaluationHistory.map((point) => point.trigger)).toEqual([
            'initial',
            'cadence',
        ]);
        expect(history.evaluationHistory.find(
            (point) => point.trigger === 'cadence',
        )?.model).toEqual(history.trendHistory[49]?.model);
        const beforePause = evidenceMessages(capture.messages);
        expect(beforePause.filter((message) => message.latestEvaluation?.trigger === 'cadence'))
            .toHaveLength(1);
        expect(beforePause.filter((message) => message.liveSignal)).toHaveLength(2);
        expect(beforePause.filter((message) => message.latestEvaluation?.trigger === 'checkpoint'))
            .toHaveLength(0);
        expect(beforePause.length).toBeLessThanOrEqual(15);
        expect(beforePause.every(isWorkerToMainMessage)).toBe(true);

        capture.dispatch({ type: 'stopTraining', protocolVersion: WORKER_PROTOCOL_VERSION });
        await flushMicrotasks();
        history = workerApi.getMetricHistoryV2();
        const pause = history.evaluationHistory.at(-1)!;
        expect(pause.trigger).toBe('pause');
        expect(pause.model).toEqual(history.trendHistory.at(-1)?.model);
        expect(evidenceMessages(capture.messages).at(-1)?.latestEvaluation).toEqual(pause);
    });

    it('publishes a frame of the final model on pause when back-pressure skipped the last ones', async () => {
        vi.useFakeTimers();
        vi.stubGlobal('crossOriginIsolated', false);
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        workerApi.updateDemand({ ...DEFAULT_DEMAND, gridInterval: 1 });

        // No frameAck is sent, so only the first tick can post a frame.
        capture.dispatch({ type: 'startTraining', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 5 });
        await flushMicrotasks();
        await vi.advanceTimersByTimeAsync(100);
        const lastWhileRunning = snapshotMessages(capture.messages).at(-1)!;

        capture.dispatch({ type: 'stopTraining', protocolVersion: WORKER_PROTOCOL_VERSION });
        await flushMicrotasks();

        const pause = workerApi.getMetricHistoryV2().evaluationHistory.at(-1)!;
        const frame = snapshotMessages(capture.messages).at(-1)!;
        expect(lastWhileRunning.model!.step).toBeLessThan(pause.model.step);
        expect(frame.model).toEqual(pause.model);
        expect(frame.outputGrid).toBeDefined();
        const status = capture.messages.map((message) => (message as { type?: string }).type).lastIndexOf('status');
        expect(capture.messages.indexOf(frame)).toBeLessThan(status);
    });

    it('publishes live batch loss from the exact post-update model revision', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const original = Network.prototype.trainBatchIndexedV2;
        let observation: {
            revision: number;
            step: number;
            preUpdateDataLoss: number;
            postUpdateDataLoss: number;
            evaluatedPostUpdateDataLoss: number;
        } | undefined;
        vi.spyOn(Network.prototype, 'trainBatchIndexedV2').mockImplementation(function (
            this: Network,
            ...args: Parameters<Network['trainBatchIndexedV2']>
        ) {
            const result = original.apply(this, args);
            const selectedInputs: number[][] = [];
            const selectedTargets: number[][] = [];
            for (let ordinal = args[3]; ordinal < args[4]; ordinal++) {
                const sampleIndex = args[2][ordinal]!;
                selectedInputs.push(args[0][sampleIndex]!);
                selectedTargets.push(args[1][sampleIndex]!);
            }
            observation = {
                revision: result.revision,
                step: result.step,
                preUpdateDataLoss: result.objective.dataLoss,
                postUpdateDataLoss: result.postUpdateDataLoss,
                evaluatedPostUpdateDataLoss: this.evaluateDataLoss(
                    selectedInputs,
                    selectedTargets,
                    args[5].objective,
                ),
            };
            return result;
        });

        const stepped = await workerApi.stepExperimentV2(1);
        const live = stepped.evidence.liveSignal!;

        expect(observation).toBeDefined();
        expect(observation!.postUpdateDataLoss)
            .toBe(observation!.evaluatedPostUpdateDataLoss);
        expect(observation!.postUpdateDataLoss).not.toBe(observation!.preUpdateDataLoss);
        expect(live.dataLoss).toBe(observation!.postUpdateDataLoss);
        expect(live.model).toMatchObject({
            revision: observation!.revision,
            step: observation!.step,
        });
    });

    it('forces current manual-step evidence and resets to a fresh generation', async () => {
        const fixtures = await createScientificTrustFixtures();
        const initial = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const stepped = await workerApi.stepExperimentV2(1);

        expect(stepped.runId).toBe(initial.runId);
        expect(stepped.evidence.latestEvaluation).toMatchObject({
            trigger: 'manual-step',
            model: { generationId: initial.runId, step: 1 },
        });
        expect(stepped.evidence.liveSignal?.model)
            .toEqual(stepped.evidence.latestEvaluation?.model);

        const reset = await workerApi.resetExperimentV2();
        expect(reset.runId).toBe(initial.runId + 1);
        expect(reset.evidence.latestEvaluation).toMatchObject({
            trigger: 'initial',
            evaluationId: 1,
            model: {
                generationId: reset.runId,
                revision: 0,
                step: 0,
                epoch: 0,
            },
        });
        expect(workerApi.getMetricHistoryV2().trendHistory).toEqual([]);
    });

    it('rejects unrepresentable parameters before writing any shared plot or posting a snapshot', async () => {
        vi.stubGlobal('crossOriginIsolated', true);
        const capture = createCapturingPort(true);
        workerApi.setStreamPort(capture.port);
        const fixtures = await createScientificTrustFixtures();
        const none = { ...DEFAULT_DEMAND, needDecisionBoundary: false, needNeuronGrids: false };
        workerApi.updateDemand(none);
        capture.messages.length = 0;
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const handshake = capture.messages.find((v) => (v as { type: string }).type === 'sharedBuffers');
        const control = new Int32Array((handshake as { control: SharedArrayBuffer }).control);
        const before = control.slice();
        vi.spyOn(Network.prototype, 'getBiasesFlat').mockImplementationOnce(() => {
            throw new NonFiniteNumericalError('biases[0][0]', Infinity);
        });
        workerApi.updateDemand({ ...none, needDecisionBoundary: true, needNeuronGrids: true });
        await flushMicrotasks(20);
        expect(control).toEqual(before);
        expect(snapshotMessages(capture.messages)).toHaveLength(0);
        expect(capture.messages).toContainEqual(expect.objectContaining({
            type: 'status', status: 'paused', pauseReason: 'diverged',
        }));
    });

    it('publishes requested plots when Pause cancels the next tick after a demand change', async () => {
        vi.useFakeTimers();
        vi.stubGlobal('crossOriginIsolated', false);
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        workerApi.updateDemand({ ...DEFAULT_DEMAND, needDecisionBoundary: false, needNeuronGrids: false });
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        capture.dispatch({ type: 'startTraining', stepsPerFrame: 5 });
        await vi.advanceTimersByTimeAsync(20);
        const first = snapshotMessages(capture.messages).at(-1)!;
        expect(first.model?.step).toBe(5);
        expect(first.artifacts?.neuronGrids).toBeUndefined();
        capture.dispatch({ type: 'frameAck', runId: first.runId, snapshotId: first.snapshotId });
        capture.dispatch({ type: 'updateDemand', demand: {
            ...DEFAULT_DEMAND, needDecisionBoundary: true, needNeuronGrids: true,
        } });
        capture.dispatch({ type: 'stopTraining' });
        await vi.advanceTimersByTimeAsync(100);
        const last = snapshotMessages(capture.messages).at(-1)!;
        expect(last.artifacts?.neuronGrids?.model).toEqual(first.model);
        expect(last.artifacts?.decisionBoundary?.model).toEqual(first.model);
        expect(evidenceMessages(capture.messages).at(-1)?.latestEvaluation?.model).toEqual(first.model);
        expect(capture.messages.at(-1)).toMatchObject({ type: 'status', status: 'paused', modelRevision: 5 });
    });

    it('only frees a live snapshot lease for its exact generation and frame', async () => {
        vi.useFakeTimers();
        vi.stubGlobal('crossOriginIsolated', false);
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        workerApi.updateDemand({ ...DEFAULT_DEMAND, needDecisionBoundary: false, needNeuronGrids: false });
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        workerApi.updateDemand({ ...DEFAULT_DEMAND, needDecisionBoundary: true, needNeuronGrids: true });
        await flushMicrotasks();
        const old = snapshotMessages(capture.messages).at(-1)!;
        expect(old.model?.step).toBe(0);
        capture.dispatch({ type: 'startTraining', stepsPerFrame: 1 });
        await vi.advanceTimersByTimeAsync(20);
        const live = snapshotMessages(capture.messages).at(-1)!;
        expect(live.model?.step).toBe(1);
        capture.dispatch({ type: 'frameAck', runId: old.runId, snapshotId: old.snapshotId });
        capture.dispatch({ type: 'frameAck', runId: live.runId + 1, snapshotId: live.snapshotId });
        await vi.advanceTimersByTimeAsync(20);
        expect(snapshotMessages(capture.messages)).toHaveLength(2);
        expect(capture.messages).not.toContainEqual(expect.objectContaining({ type: 'worker-error' }));
        capture.dispatch({ type: 'frameAck', runId: live.runId, snapshotId: live.snapshotId });
        await vi.advanceTimersByTimeAsync(20);
        expect(snapshotMessages(capture.messages)).toHaveLength(3);
        capture.dispatch({ type: 'stopTraining' });
        await flushMicrotasks();
    });

    it('refreshes newly visible paused grids without advancing model or evidence history', async () => {
        vi.stubGlobal('crossOriginIsolated', false);
        const fixtures = await createScientificTrustFixtures();
        workerApi.updateDemand({ ...DEFAULT_DEMAND, needDecisionBoundary: false, needNeuronGrids: false });
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const stepped = await workerApi.stepExperimentV2(2);
        const history = workerApi.getMetricHistoryV2();
        capture.messages.length = 0;
        workerApi.updateDemand({ ...DEFAULT_DEMAND, needDecisionBoundary: true, needNeuronGrids: true });
        await flushMicrotasks();
        const frames = snapshotMessages(capture.messages);
        expect(frames).toHaveLength(1);
        expect(frames[0].model).toEqual(stepped.evidence.latestEvaluation!.model);
        expect(frames[0].outputGrid?.length).toBeGreaterThan(0);
        expect(frames[0].neuronGrids?.length).toBeGreaterThan(0);
        expect(frames[0].artifacts?.neuronGrids?.model).toEqual(frames[0].model);
        expect(frames[0].checkpointTimeline).toEqual(stepped.checkpointTimeline);
        expect(workerApi.getMetricHistoryV2()).toEqual(history);
        expect(evidenceMessages(capture.messages)).toHaveLength(0);
    });

    it.each(['cadence-only', 'hide-other-region'] as const)(
        'preserves a queued paused neuron refresh after %s demand supersession', async (change) => {
            vi.stubGlobal('crossOriginIsolated', false);
            const preset = PREPARED_PRESETS.find((entry) => entry.id === 'three-class-clusters')!;
            const initialDemand = { ...DEFAULT_DEMAND, needDecisionBoundary: true, needNeuronGrids: false };
            workerApi.updateDemand(initialDemand);
            const capture = createCapturingPort();
            workerApi.setStreamPort(capture.port);
            const initialized = await workerApi.initializeExperimentV2(requestForPrepared(preset.prepared));
            // Real asynchronous artifact validation occupies the ordered lane.
            const artifact = workerApi.captureRunArtifact({
                id: '00000000-0000-0000-0000-000000000012',
                createdAt: '2026-09-12T12:00:00.000Z',
                updatedAt: '2026-09-12T12:00:00.000Z',
            });
            await Promise.resolve();
            // Capture publishes its own evaluation before awaiting validation;
            // only the following display-demand updates must preserve history.
            const history = workerApi.getMetricHistoryV2();
            capture.messages.length = 0;
            const visible = { ...initialDemand, needNeuronGrids: true };
            workerApi.updateDemand(visible);
            workerApi.updateDemand(change === 'cadence-only'
                ? { ...visible, gridInterval: 9, activationHistogramInterval: 11 }
                : { ...visible, needDecisionBoundary: false });
            expect(snapshotMessages(capture.messages)).toHaveLength(0);
            await artifact;
            await flushMicrotasks();
            const frames = snapshotMessages(capture.messages);
            expect(frames).toHaveLength(1);
            expect(isWorkerToMainMessage(frames[0])).toBe(true);
            expect(frames[0].neuronGrids?.length).toBeGreaterThan(0);
            if (change === 'hide-other-region') {
                expect(frames[0].multiclassClassGrid).toBeUndefined();
                expect(frames[0].artifacts?.decisionBoundary).toBeUndefined();
            } else {
                expect(frames[0].multiclassClassGrid?.length).toBeGreaterThan(0);
            }
            expect(frames[0].model).toEqual(initialized.evidence.latestEvaluation!.model);
            expect(frames[0].artifacts?.neuronGrids?.model).toEqual(frames[0].model);
            expect(frames[0].checkpointTimeline).toEqual(initialized.checkpointTimeline);
            expect(workerApi.getMetricHistoryV2()).toEqual(history);
            expect(evidenceMessages(capture.messages)).toHaveLength(0);
        },
    );

    it('drops superseded paused demand and keeps multiclass neuron-only provenance precise', async () => {
        vi.stubGlobal('crossOriginIsolated', true);
        const fixtures = await createScientificTrustFixtures();
        const none = { ...DEFAULT_DEMAND, needDecisionBoundary: false, needNeuronGrids: false, needLayerStats: false };
        workerApi.updateDemand(none);
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        capture.messages.length = 0;
        workerApi.updateDemand({ ...none, needDecisionBoundary: true });
        workerApi.updateDemand(none);
        await flushMicrotasks();
        expect(snapshotMessages(capture.messages)).toHaveLength(0);
        workerApi.updateDemand({ ...none, needNeuronGrids: true });
        await flushMicrotasks();
        const frames = snapshotMessages(capture.messages);
        expect(frames).toHaveLength(1);
        expect(frames[0].sharedSeq).toBeDefined();
        expect(frames[0].neuronGridLayout?.count).toBeGreaterThan(0);
        expect(frames[0].artifacts?.neuronGrids).toBeDefined();
        // Scalar neuron computation currently also supplies its exact output;
        // a multiclass neuron-only frame must not claim a scalar boundary.
        const preset = PREPARED_PRESETS.find((entry) => entry.id === 'three-class-clusters')!;
        await workerApi.initializeExperimentV2(requestForPrepared(preset.prepared));
        workerApi.updateDemand(none);
        capture.messages.length = 0;
        workerApi.updateDemand({ ...none, needNeuronGrids: true });
        await flushMicrotasks();
        const multi = snapshotMessages(capture.messages).at(-1);
        expect(isWorkerToMainMessage(multi)).toBe(true);
        expect(multi?.artifacts?.neuronGrids).toBeDefined();
        expect(multi?.artifacts?.decisionBoundary).toBeUndefined();
        expect(multi?.multiclassClassGrid).toBeUndefined();
    });

    it('produces multiclass hidden and all output neuron grids without a scalar boundary', async () => {
        const preset = PREPARED_PRESETS.find((entry) => entry.id === 'three-class-clusters')!;
        workerApi.updateDemand({ ...DEFAULT_DEMAND, needDecisionBoundary: true, needNeuronGrids: true });
        const initial = await workerApi.initializeExperimentV2(requestForPrepared(preset.prepared));
        const grid = initial.snapshot.neuronGrids;
        const total = preset.prepared.document.recipe.model.hiddenLayers.reduce((sum, width) => sum + width, 0) + 3;
        const gridSize = initial.snapshot.gridSize ** 2;
        expect(grid).toBeInstanceOf(Float32Array);
        expect(grid).toHaveLength(total * gridSize);
        expect(initial.snapshot.outputGrid).toHaveLength(0);
        expect(initial.snapshot.multiclassBoundary?.classGrid).toHaveLength(gridSize);
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        workerApi.updateDemand({ ...DEFAULT_DEMAND, needDecisionBoundary: false, needNeuronGrids: false });
        workerApi.updateDemand({ ...DEFAULT_DEMAND, needDecisionBoundary: true, needNeuronGrids: true });
        await flushMicrotasks();
        const frame = snapshotMessages(capture.messages).at(-1);
        expect(frame?.neuronGrids).toHaveLength(total * gridSize);
        expect(frame?.multiclassClassGrid).toHaveLength(gridSize);
        expect(frame?.sharedSeq).toBeUndefined();
        expect(isWorkerToMainMessage(frame)).toBe(true);
        const flat = grid as Float32Array;
        for (const sample of [0, Math.floor(gridSize / 2), gridSize - 1]) {
            const probabilities = [0, 1, 2].map((offset) => flat[(total - 3 + offset) * gridSize + sample]);
            expect(probabilities.every((value) => value >= 0 && value <= 1)).toBe(true);
            expect(probabilities.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 6);
        }
    });

    it('returns exact direct artifact provenance and omits cadence-reused binary grids', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        workerApi.updateDemand({
            ...DEFAULT_DEMAND,
            needDecisionBoundary: true,
            needNeuronGrids: true,
            needLayerStats: true,
            needActivationHistograms: true,
            needConfusionMatrix: true,
            gridInterval: 2,
            activationHistogramInterval: 2,
        });

        const produced = await workerApi.stepExperimentV2(1);
        const pair = produced.evidence.latestEvaluation!;
        const predictionBasis = {
            kind: 'prediction-grid',
            pointCount: produced.snapshot.gridSize * produced.snapshot.gridSize,
            domain: [-1, 1, -1, 1],
        } as const;
        expect(produced.snapshot.outputGrid).toHaveLength(predictionBasis.pointCount);
        expect(produced.snapshot.neuronGrids).toBeInstanceOf(Float32Array);
        expect(produced.snapshot.activationHistograms?.bins).toBeInstanceOf(Float32Array);
        expect(produced.snapshot.layerStats?.length).toBeGreaterThan(0);
        expect(produced.snapshot.testMetrics.confusionMatrix)
            .toEqual(pair.test.values.confusionMatrix);
        expect(produced.artifacts?.decisionBoundary).toEqual({
            model: pair.model,
            dataset: pair.dataset,
            objectiveKey: pair.objectiveKey,
            basis: predictionBasis,
        });
        expect(produced.artifacts?.neuronGrids).toEqual({
            model: pair.model,
            dataset: pair.dataset,
            objectiveKey: pair.objectiveKey,
            basis: predictionBasis,
        });
        expect(produced.artifacts?.activationStatistics).toMatchObject({
            model: pair.model,
            dataset: pair.dataset,
            objectiveKey: pair.objectiveKey,
            basis: {
                kind: 'bounded-sample',
                split: 'train',
                sampleCount: Math.min(128, pair.dataset.trainCount),
                populationCount: pair.dataset.trainCount,
            },
        });
        expect(produced.artifacts?.activationHistogram).toEqual(
            produced.artifacts?.activationStatistics,
        );
        expect(produced.artifacts?.confusionMatrix).toEqual({
            model: pair.model,
            dataset: pair.dataset,
            objectiveKey: pair.objectiveKey,
            basis: pair.test.basis,
        });
        expect(Number.isSafeInteger(produced.layerStatsGradientRevision)).toBe(true);
        expect(produced.layerStatsGradientRevision).toBeGreaterThanOrEqual(0);
        expect(produced.layerStatsGradientRevision).toBeLessThanOrEqual(pair.model.revision);

        const reused = await workerApi.stepExperimentV2(1);
        expect(reused.snapshot.outputGrid).toHaveLength(0);
        expect(reused.snapshot.neuronGrids).toBeUndefined();
        expect(reused.snapshot.activationHistograms).toBeUndefined();
        expect(reused.artifacts?.decisionBoundary).toBeUndefined();
        expect(reused.artifacts?.neuronGrids).toBeUndefined();
        expect(reused.artifacts?.activationHistogram).toBeUndefined();
        expect(reused.artifacts?.activationStatistics).toBeDefined();
        expect(reused.artifacts?.confusionMatrix).toBeDefined();
    });

    it('returns current direct provenance for multiclass boundary and confusion artifacts', async () => {
        const multiclassPrepared = PREPARED_PRESETS.find(
            (entry) => entry.id === 'three-class-clusters',
        )?.prepared;
        if (!multiclassPrepared) throw new Error('missing three-class recipe');
        await workerApi.initializeExperimentV2(requestForPrepared(multiclassPrepared));
        workerApi.updateDemand({
            ...DEFAULT_DEMAND,
            needDecisionBoundary: true,
            needNeuronGrids: true,
            needConfusionMatrix: true,
            gridInterval: 1,
        });

        const produced = await workerApi.stepExperimentV2(1);
        const pair = produced.evidence.latestEvaluation!;
        expect(produced.snapshot.outputGrid).toHaveLength(0);
        expect(produced.snapshot.multiclassBoundary?.classGrid).toHaveLength(
            produced.snapshot.gridSize * produced.snapshot.gridSize,
        );
        expect(produced.snapshot.multiclassBoundary?.confidenceGrid).toHaveLength(
            produced.snapshot.gridSize * produced.snapshot.gridSize,
        );
        expect(produced.snapshot.neuronGrids).toBeInstanceOf(Float32Array);
        expect(produced.snapshot.testMetrics.multiclassConfusionMatrix)
            .toEqual(pair.test.values.confusionMatrix);
        expect(produced.artifacts?.decisionBoundary).toEqual({
            model: pair.model,
            dataset: pair.dataset,
            objectiveKey: pair.objectiveKey,
            basis: {
                kind: 'prediction-grid',
                pointCount: produced.snapshot.gridSize * produced.snapshot.gridSize,
                domain: [-1, 1, -1, 1],
            },
        });
        expect(produced.artifacts?.neuronGrids).toEqual(produced.artifacts?.decisionBoundary);
        expect(produced.artifacts?.confusionMatrix).toEqual({
            model: pair.model,
            dataset: pair.dataset,
            objectiveKey: pair.objectiveKey,
            basis: pair.test.basis,
        });
    });

    it('does not let a pending producer publish into the next Play session of the same run', async () => {
        vi.useFakeTimers();
        vi.stubGlobal('crossOriginIsolated', false);
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        workerApi.updateDemand({ ...DEFAULT_DEMAND, gridInterval: 1 });
        workerApi.setWebGpuEnabled(true);
        const gpu = createDeferredGpuReadback();
        setGpuPredictorForTests(gpu.predictor);
        capture.dispatch({ type: 'startTraining', stepsPerFrame: 1 });
        await vi.advanceTimersByTimeAsync(20);
        expect(gpu.predictor.predictGridWithNeuronsInto).toHaveBeenCalledTimes(1);
        capture.dispatch({ type: 'stopTraining' });
        await flushMicrotasks();
        workerApi.setWebGpuEnabled(false);
        capture.dispatch({ type: 'startTraining', stepsPerFrame: 1 });
        await flushMicrotasks();
        capture.messages.length = 0;
        gpu.release();
        await flushMicrotasks(20);
        expect(capture.messages).toEqual([]);
        await vi.advanceTimersByTimeAsync(20);
        expect(snapshotMessages(capture.messages).map((frame) => frame.model.step)).toEqual([2]);
        capture.dispatch({ type: 'stopTraining' });
        await flushMicrotasks();
    });

    describe('optional GPU transport', () => {
        async function setup() {
            vi.useFakeTimers();
            vi.stubGlobal('crossOriginIsolated', false);
            const fixtures = await createScientificTrustFixtures();
            const capture = createCapturingPort(true);
            workerApi.setStreamPort(capture.port);
            await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
            workerApi.updateDemand({ ...DEFAULT_DEMAND, gridInterval: 1 });
            workerApi.setWebGpuEnabled(true);
            return capture;
        }

        // Each advance covers one training tick and acknowledges only the
        // frame actually delivered over the structured-clone transfer path.
        async function drain(capture: ReturnType<typeof createCapturingPort>, ticks: number) {
            const frames: WorkerSnapshotMessage[] = [];
            for (let i = 0; i < ticks; i++) {
                const before = capture.messages.length;
                await vi.advanceTimersByTimeAsync(16);
                for (const frame of snapshotMessages(capture.messages.slice(before))) {
                    frames.push(frame);
                    capture.dispatch({ type: 'frameAck', runId: frame.runId, snapshotId: frame.snapshotId });
                }
            }
            return frames;
        }

        it('keeps CPU frames moving during one device setup and retries only after a toggle', async () => {
            const capture = await setup();
            const detection = deferred<DetectedGpuDevice | null>();
            const detect = vi.fn(() => detection.promise);
            setGpuInitializationForTests({ detect });
            capture.dispatch({ type: 'startTraining', stepsPerFrame: 1 });
            const pending = await drain(capture, 5);
            expect(pending.map((frame) => frame.model.step)).toEqual([1, 2, 3, 4, 5]);
            expect(pending[0].artifacts?.decisionBoundary?.model).toEqual(pending[0].model);
            expect(detect).toHaveBeenCalledTimes(1);
            detection.resolve(null);
            expect(await drain(capture, 5)).toHaveLength(5);
            expect(detect).toHaveBeenCalledTimes(1);
            workerApi.setWebGpuEnabled(false);
            workerApi.setWebGpuEnabled(true);
            expect(await drain(capture, 3)).toHaveLength(3);
            expect(detect).toHaveBeenCalledTimes(2);
            capture.dispatch({ type: 'stopTraining' });
            await flushMicrotasks();
        });

        it('does not install an obsolete setup after GPU off and back on in the same run', async () => {
            const capture = await setup();
            const first = deferred<DetectedGpuDevice | null>();
            const create = vi.fn();
            const detect = vi.fn().mockReturnValueOnce(first.promise).mockResolvedValue(null);
            setGpuInitializationForTests({ detect, create });
            capture.dispatch({ type: 'startTraining', stepsPerFrame: 1 });
            await drain(capture, 1);
            workerApi.setWebGpuEnabled(false);
            workerApi.setWebGpuEnabled(true);
            first.resolve({} as DetectedGpuDevice);
            await flushMicrotasks();
            expect(create).not.toHaveBeenCalled();
            expect(await drain(capture, 3)).toHaveLength(3);
            expect(detect).toHaveBeenCalledTimes(2);
            capture.dispatch({ type: 'stopTraining' });
            await flushMicrotasks();
        });

        it('retires a hung readback without blocking the stream or exposing active buffers', async () => {
            const capture = await setup();
            const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
            const gpu = createDeferredGpuReadback();
            const cpu = vi.spyOn(Network.prototype, 'predictGridWithNeuronsInto');
            setGpuPredictorForTests(gpu.predictor);
            capture.dispatch({ type: 'startTraining', stepsPerFrame: 1 });
            // Inside the read limit only the next frame waits.
            expect(await drain(capture, 15)).toEqual([]);
            expect(gpu.predictor.dispose).not.toHaveBeenCalled();
            const frames = await drain(capture, 7);
            expect(frames.length).toBeGreaterThanOrEqual(5);
            expect(frames[0].artifacts?.neuronGrids?.model).toEqual(frames[0].model);
            // Training advanced on every tick, including while the read hung.
            expect(frames[0].model.step).toBeGreaterThanOrEqual(16);
            expect(frames.at(-1)?.model.step).toBe(22);
            expect(gpu.predictor.dispose).toHaveBeenCalledTimes(1);
            const [output, neurons] = gpu.predictor.predictGridWithNeuronsInto.mock.calls[0];
            // Timeout must not transfer or reuse buffers a late device may still fill.
            expect(output.byteLength).toBeGreaterThan(0);
            expect(neurons.byteLength).toBeGreaterThan(0);
            expect(Object.is(cpu.mock.calls[0][1], output)).toBe(false);
            expect(Object.is(cpu.mock.calls[0][2], neurons)).toBe(false);
            gpu.release();
            const next = await drain(capture, 4);
            expect(next.map((frame) => frame.model.step)).toEqual([23, 24, 25, 26]);
            for (const frame of [...frames, ...next]) {
                expect(frame.outputGrid?.includes(gpu.staleValue)).not.toBe(true);
                expect(frame.neuronGrids?.includes(gpu.staleValue)).not.toBe(true);
            }
            expect(gpu.predictor.predictGridWithNeuronsInto).toHaveBeenCalledTimes(1);
            expect(warn).toHaveBeenCalledTimes(1);
            capture.dispatch({ type: 'stopTraining' });
            await flushMicrotasks();
        });

        // Goes through real setup, with reads that take as long as `delays` says.
        function installSlowDevice(delays: (number | 'hang')[]) {
            const read = () => {
                const delay = delays.shift() ?? 0;
                if (delay === 'hang') return new Promise<void>(() => undefined);
                return delay === 0 ? Promise.resolve()
                    : new Promise<void>((resolve) => { setTimeout(resolve, delay); });
            };
            const predictor = {
                setGridInputs: vi.fn(),
                updateWeights: vi.fn(),
                predictGridInto: vi.fn((output: Float32Array) => {
                    output.fill(0.25);
                    return read();
                }),
                predictGridWithNeuronsInto: vi.fn((output: Float32Array, neurons: Float32Array) => {
                    output.fill(0.25);
                    neurons.fill(0.75);
                    return read();
                }),
                dispose: vi.fn(),
            };
            setGpuInitializationForTests({
                detect: async () => ({}) as DetectedGpuDevice,
                create: () => predictor as unknown as ReturnType<NonNullable<GpuDetectionOverrides['create']>>,
            });
            return predictor;
        }

        it('keeps the predictor when its first reads are slower than one tick', async () => {
            const capture = await setup();
            const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
            const predictor = installSlowDevice([50, 50]);
            capture.dispatch({ type: 'startTraining', stepsPerFrame: 1 });
            const frames = await drain(capture, 20);
            expect(predictor.dispose).not.toHaveBeenCalled();
            expect(warn).not.toHaveBeenCalled();
            expect(predictor.predictGridWithNeuronsInto.mock.calls.length).toBeGreaterThan(1);
            const drawn = frames.filter((frame) => frame.outputGrid).at(-1);
            expect(drawn?.outputGrid?.[0]).toBe(0.25);
            expect(drawn?.neuronGrids?.[0]).toBe(0.75);
            capture.dispatch({ type: 'stopTraining' });
            await flushMicrotasks();
        });

        it('keeps CPU plots moving during a hung warm-up, then drops the GPU path', async () => {
            const capture = await setup();
            const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
            const cpu = vi.spyOn(Network.prototype, 'predictGridWithNeuronsInto');
            const predictor = installSlowDevice(['hang']);
            capture.dispatch({ type: 'startTraining', stepsPerFrame: 1 });
            const pending = await drain(capture, 10);
            expect(pending.map((frame) => frame.model.step)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
            expect(predictor.predictGridInto).toHaveBeenCalledTimes(1);
            // The warm-up writes only into its own throwaway array.
            const [warmup] = predictor.predictGridInto.mock.calls[0];
            expect(cpu.mock.calls.some((call) => Object.is(call[1], warmup))).toBe(false);
            expect(predictor.dispose).not.toHaveBeenCalled();
            await vi.advanceTimersByTimeAsync(5_000);
            expect(predictor.dispose).toHaveBeenCalledTimes(1);
            expect(warn).toHaveBeenCalledTimes(1);
            // Release the one frame delivered during that jump.
            const held = snapshotMessages(capture.messages).at(-1)!;
            capture.dispatch({ type: 'frameAck', runId: held.runId, snapshotId: held.snapshotId });
            expect((await drain(capture, 3)).length).toBeGreaterThanOrEqual(2);
            expect(predictor.predictGridWithNeuronsInto).not.toHaveBeenCalled();
            capture.dispatch({ type: 'stopTraining' });
            await flushMicrotasks();
        });

        it('discards a warm-up that finishes after the GPU was switched off', async () => {
            const capture = await setup();
            const predictor = installSlowDevice([50]);
            capture.dispatch({ type: 'startTraining', stepsPerFrame: 1 });
            await drain(capture, 2);
            expect(predictor.predictGridInto).toHaveBeenCalledTimes(1);
            workerApi.setWebGpuEnabled(false);
            await drain(capture, 5);
            expect(predictor.dispose).toHaveBeenCalledTimes(1);
            expect(predictor.predictGridWithNeuronsInto).not.toHaveBeenCalled();
            capture.dispatch({ type: 'stopTraining' });
            await flushMicrotasks();
        });

        it('warns once and uses CPU after an operational GPU failure until reset', async () => {
            const capture = await setup();
            const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
            const gpu = createDeferredGpuReadback();
            gpu.predictor.predictGridWithNeuronsInto.mockRejectedValue(new Error('readback unavailable'));
            const detect = vi.fn().mockResolvedValue(null);
            setGpuInitializationForTests({ detect });
            setGpuPredictorForTests(gpu.predictor);
            capture.dispatch({ type: 'startTraining', stepsPerFrame: 1 });
            const frames = await drain(capture, 8);
            expect(frames).toHaveLength(8);
            expect(frames.filter((frame) => frame.outputGrid)).toHaveLength(4);
            expect(gpu.predictor.predictGridWithNeuronsInto).toHaveBeenCalledTimes(1);
            expect(gpu.predictor.dispose).toHaveBeenCalledTimes(1);
            expect(warn).toHaveBeenCalledTimes(1);
            expect(detect).not.toHaveBeenCalled();
            await workerApi.resetExperimentV2();
            capture.dispatch({ type: 'startTraining', stepsPerFrame: 1 });
            await drain(capture, 4);
            expect(detect).toHaveBeenCalledTimes(1);
            capture.dispatch({ type: 'stopTraining' });
            await flushMicrotasks();
        });

        it('keeps timely GPU results and rejects nonfinite output rather than masking it on CPU', async () => {
            const capture = await setup();
            const gpu = createDeferredGpuReadback();
            gpu.predictor.predictGridWithNeuronsInto.mockImplementation(async (output, neurons) => {
                output.fill(0.25);
                neurons.fill(0.75);
            });
            const cpu = vi.spyOn(Network.prototype, 'predictGridWithNeuronsInto');
            setGpuPredictorForTests(gpu.predictor);
            capture.dispatch({ type: 'startTraining', stepsPerFrame: 1 });
            const frames = await drain(capture, 3);
            expect(frames[0].outputGrid?.[0]).toBe(0.25);
            expect(frames[2].neuronGrids?.[0]).toBe(0.75);
            expect(frames[2].artifacts?.decisionBoundary?.model).toEqual(frames[2].model);
            gpu.predictor.predictGridWithNeuronsInto.mockImplementation(async (output) => {
                output.fill(Number.NaN);
            });
            const next = await drain(capture, 4);
            expect(next.map((frame) => frame.model.step)).toEqual([4]);
            expect(cpu).not.toHaveBeenCalled();
            expect(capture.messages).toContainEqual(expect.objectContaining({
                type: 'status', status: 'paused', pauseReason: 'diverged',
            }));
        });
    });

    it('discards a deferred GPU readback after a training mutation and recomputes on CPU', async () => {
        vi.useFakeTimers();
        vi.stubGlobal('crossOriginIsolated', false);
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        workerApi.updateDemand({
            ...DEFAULT_DEMAND,
            gridInterval: 1,
        });
        workerApi.setWebGpuEnabled(true);
        const gpu = createDeferredGpuReadback();
        setGpuPredictorForTests(gpu.predictor);
        const cpu = vi.spyOn(Network.prototype, 'predictGridWithNeuronsInto');

        capture.dispatch({ type: 'startTraining', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 1 });
        await flushMicrotasks();
        vi.advanceTimersByTime(20);
        await flushMicrotasks();
        expect(gpu.predictor.predictGridWithNeuronsInto).toHaveBeenCalledTimes(1);

        const current = await workerApi.stepExperimentV2(1);
        cpu.mockClear();
        gpu.release();
        await gpu.completion;
        await flushMicrotasks();

        const snapshot = snapshotMessages(capture.messages).at(-1);
        expect(cpu).toHaveBeenCalledTimes(1);
        expect(snapshot?.artifacts?.decisionBoundary?.model).toEqual(
            current.evidence.latestEvaluation?.model,
        );
        expect(snapshot?.outputGrid).toBeInstanceOf(Float32Array);
        expect(snapshot?.outputGrid?.some((value) => value === gpu.staleValue)).toBe(false);
        capture.dispatch({ type: 'stopTraining', protocolVersion: WORKER_PROTOCOL_VERSION });
        await flushMicrotasks();
    });

    it('discards a deferred output-only GPU readback after neuron demand changes', async () => {
        vi.useFakeTimers();
        vi.stubGlobal('crossOriginIsolated', false);
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        workerApi.updateDemand({
            ...DEFAULT_DEMAND,
            needNeuronGrids: false,
            gridInterval: 1,
        });
        workerApi.setWebGpuEnabled(true);
        const gpu = createDeferredGpuReadback();
        setGpuPredictorForTests(gpu.predictor);
        const cpu = vi.spyOn(Network.prototype, 'predictGridWithNeuronsInto');

        capture.dispatch({ type: 'startTraining', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 1 });
        await flushMicrotasks();
        vi.advanceTimersByTime(20);
        await flushMicrotasks();
        expect(gpu.predictor.predictGridInto).toHaveBeenCalledTimes(1);
        expect(gpu.predictor.predictGridWithNeuronsInto).not.toHaveBeenCalled();

        workerApi.updateDemand({
            ...DEFAULT_DEMAND,
            needNeuronGrids: true,
            gridInterval: 1,
        });
        gpu.release();
        await gpu.completion;
        await flushMicrotasks();

        const snapshot = snapshotMessages(capture.messages).at(-1);
        expect(cpu).toHaveBeenCalledTimes(1);
        expect(snapshot?.outputGrid?.some((value) => value === gpu.staleValue)).toBe(false);
        expect(snapshot?.neuronGrids).toBeInstanceOf(Float32Array);
        expect(snapshot?.artifacts?.decisionBoundary).toBeDefined();
        expect(snapshot?.artifacts?.neuronGrids).toBeDefined();
        capture.dispatch({ type: 'stopTraining', protocolVersion: WORKER_PROTOCOL_VERSION });
        await flushMicrotasks();
    });

    it('does not install a GPU predictor when the toggle changes during device detection', async () => {
        vi.useFakeTimers();
        vi.stubGlobal('crossOriginIsolated', false);
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        workerApi.updateDemand({ ...DEFAULT_DEMAND, gridInterval: 1 });
        workerApi.setWebGpuEnabled(true);
        const detection = deferred<DetectedGpuDevice | null>();
        const create = vi.fn();
        setGpuInitializationForTests({
            detect: () => detection.promise,
            create,
        });
        const cpu = vi.spyOn(Network.prototype, 'predictGridWithNeuronsInto');

        capture.dispatch({ type: 'startTraining', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 1 });
        await flushMicrotasks();
        vi.advanceTimersByTime(20);
        await flushMicrotasks();
        workerApi.setWebGpuEnabled(false);
        detection.resolve({} as DetectedGpuDevice);
        await detection.promise;
        await flushMicrotasks();

        expect(create).not.toHaveBeenCalled();
        expect(cpu).toHaveBeenCalledTimes(1);
        const snapshot = snapshotMessages(capture.messages).at(-1);
        expect(snapshot?.artifacts?.decisionBoundary).toBeDefined();
        capture.dispatch({ type: 'stopTraining', protocolVersion: WORKER_PROTOCOL_VERSION });
        await flushMicrotasks();
    });

    it('discards an old-generation GPU readback without disturbing new readiness', async () => {
        vi.useFakeTimers();
        vi.stubGlobal('crossOriginIsolated', false);
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        workerApi.updateDemand({
            ...DEFAULT_DEMAND,
            gridInterval: 1,
        });
        workerApi.setWebGpuEnabled(true);
        const gpu = createDeferredGpuReadback();
        setGpuPredictorForTests(gpu.predictor);
        const cpu = vi.spyOn(Network.prototype, 'predictGridWithNeuronsInto');

        capture.dispatch({ type: 'startTraining', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 1 });
        await flushMicrotasks();
        vi.advanceTimersByTime(20);
        await flushMicrotasks();
        expect(gpu.predictor.predictGridWithNeuronsInto).toHaveBeenCalledTimes(1);

        const snapshotsBeforeReset = snapshotMessages(capture.messages).length;
        const reset = await workerApi.resetExperimentV2();
        cpu.mockClear();
        gpu.release();
        await gpu.completion;
        await flushMicrotasks();

        expect(snapshotMessages(capture.messages)).toHaveLength(snapshotsBeforeReset);
        expect(cpu).not.toHaveBeenCalled();
        workerApi.setWebGpuEnabled(false);
        workerApi.updateDemand({ ...DEFAULT_DEMAND, gridInterval: 1 });
        capture.dispatch({ type: 'startTraining', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 1 });
        await flushMicrotasks();
        await vi.advanceTimersByTimeAsync(20);
        const [snapshot] = snapshotMessages(capture.messages);
        expect(snapshot?.runId).toBe(reset.runId);
        expect(snapshot?.artifacts?.decisionBoundary?.model.generationId).toBe(reset.runId);
        expect(cpu).toHaveBeenCalledTimes(1);
        capture.dispatch({ type: 'stopTraining', protocolVersion: WORKER_PROTOCOL_VERSION });
        await flushMicrotasks();
    });

    it('publishes complete binary and multiclass task metrics without legacy loss math', async () => {
        const fixtures = await createScientificTrustFixtures();
        const binary = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const binaryPair = binary.evidence.latestEvaluation!;

        for (const side of [binaryPair.train, binaryPair.test]) {
            expect(side.values.accuracy).toBeGreaterThanOrEqual(0);
            expect(side.values.accuracy).toBeLessThanOrEqual(1);
            const matrix = side.values.confusionMatrix as { tp: number; tn: number; fp: number; fn: number };
            expect(matrix.tp + matrix.tn + matrix.fp + matrix.fn).toBe(side.basis.sampleCount);
            expect(Number.isFinite(side.values.dataLoss)).toBe(true);
        }

        const multiclassPrepared = PREPARED_PRESETS.find(
            (entry) => entry.id === 'three-class-clusters',
        )?.prepared;
        if (!multiclassPrepared) throw new Error('missing three-class recipe');
        const multiclass = await workerApi.initializeExperimentV2(
            requestForPrepared(multiclassPrepared),
        );
        const multiclassPair = multiclass.evidence.latestEvaluation!;

        for (const side of [multiclassPair.train, multiclassPair.test]) {
            const matrix = side.values.confusionMatrix as {
                classCount: number;
                counts: readonly number[];
            };
            expect(matrix.classCount).toBe(3);
            expect(matrix.counts).toHaveLength(9);
            expect(matrix.counts.reduce((sum, count) => sum + count, 0))
                .toBe(side.basis.sampleCount);
            expect(Number.isFinite(side.values.dataLoss)).toBe(true);
        }
    });

    it('keeps every published history value finite', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        await workerApi.stepExperimentV2(7);

        const history = workerApi.getMetricHistoryV2();
        expect(history.trendHistory.every((point) => Number.isFinite(point.dataLoss))).toBe(true);
        expect(history.evaluationHistory.every((point) => (
            Number.isFinite(point.train.values.dataLoss)
            && Number.isFinite(point.test.values.dataLoss)
            && Number.isFinite(point.objective.regularizationPenalty)
            && Number.isFinite(point.objective.trainTotalObjective)
        ))).toBe(true);
    });

    it('captures one worker-owned save pair with bounded same-generation histories', async () => {
        const fixtures = await createScientificTrustFixtures();
        const initialized = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        await workerApi.stepExperimentV2(3);

        const record = await workerApi.captureRunArtifact({
            id: '00000000-0000-0000-0000-000000000009',
            createdAt: '2026-07-11T12:00:00.000Z',
            updatedAt: '2026-07-11T12:00:00.000Z',
            title: 'Worker evidence',
        });

        expect(record).toMatchObject({
            kind: 'nn-playground-run',
            schemaVersion: 2,
            recipe: fixtures.prepared.document.recipe,
            recipeFingerprint: fixtures.prepared.identities.recipeFingerprint,
            snapshot: {
                model: { generationId: initialized.runId, revision: 3, step: 3 },
                evaluation: {
                    trigger: 'save',
                    model: { generationId: initialized.runId, revision: 3, step: 3 },
                    dataset: { datasetKey: fixtures.prepared.identities.datasetKey },
                    objectiveKey: fixtures.prepared.identities.objectiveKey,
                },
            },
        });
        expect(record.snapshot.evaluationHistory.at(-1)).toEqual(record.snapshot.evaluation);
        expect(record.snapshot.trendHistory.length).toBeLessThanOrEqual(512);
        expect(record.snapshot.evaluationHistory.length).toBeLessThanOrEqual(256);
        expect(record.snapshot.trendHistory.every(
            (point) => point.model.generationId === initialized.runId,
        )).toBe(true);
        expect(record.snapshot.evaluationHistory.every(
            (point) => point.model.generationId === initialized.runId,
        )).toBe(true);
        expect(JSON.stringify(record)).not.toMatch(/weights|biases|parameters/i);
    });

    it('snapshots capture evidence before asynchronous validation can interleave a later step', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        await workerApi.stepExperimentV2(1);

        const pending = workerApi.captureRunArtifact({
            id: '00000000-0000-0000-0000-000000000010',
            createdAt: '2026-07-11T12:00:00.000Z',
            updatedAt: '2026-07-11T12:00:00.000Z',
        });
        const later = workerApi.stepExperimentV2(1);
        const record = await pending;
        const laterResult = await later;

        expect(record.snapshot.model.revision).toBe(1);
        expect(laterResult.evidence.latestEvaluation?.model.revision).toBe(2);
        expect(record.snapshot.evaluationHistory.at(-1)).toEqual(record.snapshot.evaluation);
    });

    it('queues capture behind an earlier delayed initialization and snapshots its generation', async () => {
        const fixtures = await createScientificTrustFixtures();
        const previous = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const preparation = deferred<SchemaResult<PreparedExperimentDocumentV2>>();
        const prepare = vi.fn(() => preparation.promise);
        setV2PrepareForTests(prepare);

        try {
            const initialization = workerApi.initializeExperimentV2(withFreshId(fixtures.request));
            await vi.waitFor(() => expect(prepare).toHaveBeenCalledTimes(1));
            let captureSettled = false;
            const capture = workerApi.captureRunArtifact({
                id: '00000000-0000-0000-0000-000000000011',
                createdAt: '2026-07-11T12:00:00.000Z',
                updatedAt: '2026-07-11T12:00:00.000Z',
            }).finally(() => { captureSettled = true; });

            await flushMicrotasks();
            expect(captureSettled).toBe(false);
            preparation.resolve({ ok: true, value: fixtures.prepared });

            const initialized = await initialization;
            const record = await capture;
            expect(initialized.runId).toBe(previous.runId + 1);
            expect(record.snapshot.model.generationId).toBe(initialized.runId);
            expect(record.snapshot.evaluation.model.generationId).toBe(initialized.runId);
        } finally {
            setV2PrepareForTests();
        }
    });

    it('queues a V2 stream pause behind an earlier delayed initialization', async () => {
        const fixtures = await createScientificTrustFixtures();
        const stream = createCapturingPort();
        workerApi.setStreamPort(stream.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const preparation = deferred<SchemaResult<PreparedExperimentDocumentV2>>();
        const prepare = vi.fn(() => preparation.promise);
        setV2PrepareForTests(prepare);

        try {
            const initialization = workerApi.initializeExperimentV2(withFreshId(fixtures.request));
            await vi.waitFor(() => expect(prepare).toHaveBeenCalledTimes(1));
            stream.dispatch({ type: 'stopTraining', protocolVersion: WORKER_PROTOCOL_VERSION });
            await flushMicrotasks();
            expect(stream.messages).not.toContainEqual(expect.objectContaining({
                type: 'status',
                status: 'paused',
            }));

            preparation.resolve({ ok: true, value: fixtures.prepared });
            const initialized = await initialization;
            await flushMicrotasks();
            expect(stream.messages).toContainEqual(expect.objectContaining({
                type: 'status',
                status: 'paused',
                runId: initialized.runId,
            }));
        } finally {
            setV2PrepareForTests();
        }
    });

    it('continues the V2 mutation queue after a queued mutation rejects', async () => {
        const fixtures = await createScientificTrustFixtures();
        const initialized = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));

        const rejected = workerApi.forceEvaluationV2('cadence' as never);
        const stepped = workerApi.stepExperimentV2(1);

        await expect(rejected).rejects.toThrow(/unsupported forced v2 evaluation trigger/i);
        await expect(stepped).resolves.toMatchObject({
            runId: initialized.runId,
            evidence: { latestEvaluation: { model: { revision: 1 } } },
        });
    });

    it('rejects malformed capture metadata before changing worker history', async () => {
        const fixtures = await createScientificTrustFixtures();
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const before = workerApi.getMetricHistoryV2();

        await expect(workerApi.captureRunArtifact({
            id: 'not-a-uuid',
            createdAt: '2026-07-11T12:00:00.000Z',
            updatedAt: '2026-07-11T12:00:00.000Z',
        })).rejects.toThrow(/capture run artifact request/i);

        expect(workerApi.getMetricHistoryV2()).toEqual(before);
    });

    it('forces and publishes an exact current pair before a comparison stop condition', async () => {
        vi.useFakeTimers();
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        const initialized = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        setRuntimeStopConditionsForTests([
            { kind: 'target', metric: 'trainObjective', threshold: 1_000_000 },
        ]);

        capture.dispatch({ type: 'startTraining', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 1 });
        await flushMicrotasks();
        await vi.advanceTimersByTimeAsync(20);

        const history = workerApi.getMetricHistoryV2();
        const live = history.trendHistory.at(-1)!;
        const pair = history.evaluationHistory.at(-1)!;
        expect(pair).toMatchObject({
            trigger: 'stop-condition',
            model: live.model,
        });
        expect(pair.model.generationId).toBe(initialized.runId);
        expect(evidenceMessages(capture.messages).some(
            (message) => message.latestEvaluation?.evaluationId === pair.evaluationId,
        )).toBe(true);
        expect(capture.messages).toContainEqual(expect.objectContaining({
            type: 'status',
            status: 'paused',
            pauseReason: 'target-loss-reached',
        }));
    });

    it('reuses an exact step-50 cadence pair instead of publishing a duplicate stop pair', async () => {
        vi.useFakeTimers();
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        setRuntimeStopConditionsForTests([
            { kind: 'target', metric: 'testDataLoss', threshold: -1 },
        ]);

        capture.dispatch({ type: 'startTraining', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 49 });
        await flushMicrotasks();
        await vi.advanceTimersByTimeAsync(20);
        capture.dispatch({ type: 'updateSpeed', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 1 });
        const delivered = snapshotMessages(capture.messages).at(-1)!;
        capture.dispatch({ type: 'frameAck', runId: delivered.runId, snapshotId: delivered.snapshotId });
        await vi.advanceTimersByTimeAsync(20);

        const step50Pairs = workerApi.getMetricHistoryV2().evaluationHistory.filter(
            (evaluation) => evaluation.model.step === 50,
        );
        const step50Evidence = evidenceMessages(capture.messages).filter(
            (message) => message.latestEvaluation?.model.step === 50,
        );
        expect(step50Pairs.map((evaluation) => evaluation.trigger)).toEqual([
            'cadence',
        ]);
        expect(step50Evidence).toHaveLength(1);

        capture.dispatch({ type: 'stopTraining', protocolVersion: WORKER_PROTOCOL_VERSION });
        await flushMicrotasks();
    });

    it('stops non-finite post-update batch loss as structured divergence without evidence or checkpoints', async () => {
        vi.useFakeTimers();
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const beforeHistory = workerApi.getMetricHistoryV2();
        const beforeMessages = capture.messages.length;
        const original = Network.prototype.trainBatchIndexedV2;
        vi.spyOn(Network.prototype, 'trainBatchIndexedV2').mockImplementation(function (
            this: Network,
            ...args: Parameters<Network['trainBatchIndexedV2']>
        ) {
            const result = original.apply(this, args);
            return {
                ...result,
                postUpdateDataLoss: Number.NaN,
            };
        });

        capture.dispatch({ type: 'startTraining', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 1 });
        await flushMicrotasks();
        await vi.advanceTimersByTimeAsync(20);

        expect(workerApi.getMetricHistoryV2()).toEqual(beforeHistory);
        expect(getV2CheckpointTimelineForTests().checkpoints).toEqual(
            expect.arrayContaining([expect.objectContaining({ id: 1, step: 0 })]),
        );
        const emitted = capture.messages.slice(beforeMessages);
        expect(evidenceMessages(emitted)).toEqual([]);
        expect(emitted).toContainEqual(expect.objectContaining({
            type: 'worker-error',
            code: 'runtime-failure',
            source: 'training',
            path: '$.objective.dataLoss',
        }));
        expect(emitted).toContainEqual(expect.objectContaining({
            type: 'status',
            status: 'paused',
            pauseReason: 'diverged',
        }));
    });

    it('translates a real engine training overflow without publishing evidence or checkpoints', async () => {
        vi.useFakeTimers();
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const beforeHistory = workerApi.getMetricHistoryV2();
        const beforeMessages = capture.messages.length;
        setV2OutputOverflowForTests();

        capture.dispatch({ type: 'startTraining', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 1 });
        await flushMicrotasks();
        await vi.advanceTimersByTimeAsync(20);

        expect(workerApi.getMetricHistoryV2()).toEqual(beforeHistory);
        expect(getV2CheckpointTimelineForTests().checkpoints).toEqual(
            expect.arrayContaining([expect.objectContaining({ id: 1, step: 0 })]),
        );
        const emitted = capture.messages.slice(beforeMessages);
        expect(evidenceMessages(emitted)).toEqual([]);
        expect(emitted).toContainEqual(expect.objectContaining({
            type: 'worker-error',
            source: 'training',
            path: '$.training.logits[0]',
        }));
        expect(emitted).toContainEqual(expect.objectContaining({
            type: 'status',
            status: 'paused',
            pauseReason: 'diverged',
        }));
    });

    it('translates a real pause evaluation overflow into terminal divergence', async () => {
        vi.useFakeTimers();
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const beforeHistory = workerApi.getMetricHistoryV2();
        const beforeMessages = capture.messages.length;
        vi.spyOn(Network.prototype, 'evaluateObjective').mockImplementation(() => {
            softmax([Number.POSITIVE_INFINITY]);
            throw new Error('unreachable');
        });

        capture.dispatch({ type: 'startTraining', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 1 });
        capture.dispatch({ type: 'stopTraining', protocolVersion: WORKER_PROTOCOL_VERSION });
        await flushMicrotasks();

        expect(workerApi.getMetricHistoryV2()).toEqual(beforeHistory);
        const emitted = capture.messages.slice(beforeMessages);
        expect(evidenceMessages(emitted)).toEqual([]);
        expect(emitted).toContainEqual(expect.objectContaining({
            type: 'worker-error',
            source: 'evaluation',
            code: 'evaluation-failed',
            path: '$.evaluation.train.logits[0]',
        }));
        expect(emitted).toContainEqual(expect.objectContaining({
            type: 'status',
            status: 'paused',
            pauseReason: 'diverged',
        }));
    });

    it('stops non-finite paired evaluation as structured divergence before evidence publication', async () => {
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const beforeHistory = workerApi.getMetricHistoryV2();
        const beforeMessages = capture.messages.length;
        const original = Network.prototype.evaluateObjective;
        vi.spyOn(Network.prototype, 'evaluateObjective').mockImplementation(function (
            this: Network,
            ...args: Parameters<Network['evaluateObjective']>
        ) {
            const result = original.apply(this, args);
            return {
                ...result,
                dataLoss: Number.POSITIVE_INFINITY,
                totalObjective: Number.POSITIVE_INFINITY,
            };
        });

        await expect(workerApi.forceEvaluationV2('stop-condition'))
            .rejects.toThrow('terminal divergence');

        expect(workerApi.getMetricHistoryV2()).toEqual(beforeHistory);
        expect(getV2CheckpointTimelineForTests().checkpoints).toEqual(
            expect.arrayContaining([expect.objectContaining({ id: 1, step: 0 })]),
        );
        const emitted = capture.messages.slice(beforeMessages);
        expect(evidenceMessages(emitted)).toEqual([]);
        expect(emitted).toContainEqual(expect.objectContaining({
            type: 'worker-error',
            code: 'evaluation-failed',
            source: 'evaluation',
            path: '$.evaluation.train.values.dataLoss',
        }));
        expect(emitted).toContainEqual(expect.objectContaining({
            type: 'status',
            status: 'paused',
            pauseReason: 'diverged',
        }));
    });

    it('streams only strict model scalars without invoking the legacy evaluator', async () => {
        vi.useFakeTimers();
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        const legacyEvaluate = vi.spyOn(Network.prototype, 'evaluate');
        await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        workerApi.updateDemand({ ...DEFAULT_DEMAND, gridInterval: 1 });

        capture.dispatch({
            type: 'startTraining',
            protocolVersion: WORKER_PROTOCOL_VERSION,
            stepsPerFrame: 1,
        });
        await flushMicrotasks();
        await vi.advanceTimersByTimeAsync(20);

        const snapshot = capture.messages.find((message): message is WorkerSnapshotMessage => (
            typeof message === 'object'
            && message !== null
            && (message as { type?: unknown }).type === 'snapshot'
        ));
        expect(snapshot).toBeDefined();
        expect(Object.keys(snapshot!.scalars).sort()).toEqual(['epoch', 'gridSize', 'step']);
        expect(legacyEvaluate).not.toHaveBeenCalled();
        expect(workerApi.getMetricHistoryV2().trendHistory).toHaveLength(1);
        capture.dispatch({ type: 'stopTraining', protocolVersion: WORKER_PROTOCOL_VERSION });
        await flushMicrotasks();
    });

    it('publishes strict artifact provenance and deterministic bounded layer statistics', async () => {
        vi.useFakeTimers();
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        const initialized = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        workerApi.updateDemand({
            ...DEFAULT_DEMAND,
            needDecisionBoundary: true,
            needNeuronGrids: false,
            needLayerStats: true,
            needActivationHistograms: true,
            needConfusionMatrix: true,
            gridInterval: 1,
            activationHistogramInterval: 1,
        });
        await flushMicrotasks();
        const pausedSnapshot = snapshotMessages(capture.messages).at(-1);
        expect(pausedSnapshot?.model?.step).toBe(0);
        const grid = vi.spyOn(Network.prototype, 'predictGridInto');
        const statistics = vi.spyOn(Network.prototype, 'computeLayerStatistics');

        capture.dispatch({ type: 'startTraining', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 1 });
        await flushMicrotasks();
        await vi.advanceTimersByTimeAsync(20);

        const snapshot = capture.messages.find((message): message is WorkerSnapshotMessage => (
            typeof message === 'object'
            && message !== null
            && (message as { type?: unknown }).type === 'snapshot'
            && (message as WorkerSnapshotMessage).model?.step === 1
        ));
        const populationCount = initialized.evidence.latestEvaluation!.dataset.trainCount;
        const sampleCount = Math.min(128, populationCount);
        expect(snapshot).toBeDefined();
        expect(snapshot?.protocolVersion).toBe(2);
        expect(snapshot?.layerStats?.length).toBeGreaterThan(0);
        expect(snapshot?.artifacts?.activationStatistics).toMatchObject({
            model: {
                generationId: initialized.runId,
                revision: 1,
                step: 1,
            },
            dataset: { trainCount: populationCount },
            objectiveKey: fixtures.prepared.identities.objectiveKey,
            basis: {
                kind: 'bounded-sample',
                split: 'train',
                sampleCount,
                populationCount,
            },
        });
        expect(snapshot?.artifacts?.decisionBoundary?.basis).toEqual({
            kind: 'prediction-grid',
            pointCount: snapshot!.scalars.gridSize ** 2,
            domain: [-1, 1, -1, 1],
        });
        expect(snapshot?.artifacts?.activationHistogram?.basis).toEqual({
            kind: 'bounded-sample',
            split: 'train',
            sampleCount,
            populationCount,
        });
        expect(pausedSnapshot?.artifacts?.confusionMatrix?.basis).toEqual({
            kind: 'full-split',
            split: 'test',
            sampleCount: initialized.evidence.latestEvaluation!.dataset.testCount,
            populationCount: initialized.evidence.latestEvaluation!.dataset.testCount,
        });
        expect(pausedSnapshot?.confusionMatrix).toEqual(
            initialized.evidence.latestEvaluation!.test.values.confusionMatrix,
        );
        expect(pausedSnapshot?.artifacts?.confusionMatrix?.model).toEqual(
            initialized.evidence.latestEvaluation!.model,
        );
        expect(pausedSnapshot?.confusionMatrixEvaluationId).toBe(
            initialized.evidence.latestEvaluation!.evaluationId,
        );
        expect(snapshot?.layerStatsGradientRevision).toBe(1);
        expect(statistics).toHaveBeenCalledTimes(1);
        expect(statistics.mock.calls[0]?.[0]).toHaveLength(populationCount);
        expect(statistics.mock.calls[0]?.[1]).toBe(128);
        expect(grid).toHaveBeenCalled();
        expect(grid.mock.invocationCallOrder[0]).toBeLessThan(
            statistics.mock.invocationCallOrder[0],
        );

        const delivered = snapshotMessages(capture.messages).at(-1)!;
        capture.dispatch({ type: 'frameAck', runId: delivered.runId, snapshotId: delivered.snapshotId });
        await vi.advanceTimersByTimeAsync(20);
        const snapshots = capture.messages.filter((message): message is WorkerSnapshotMessage => (
            typeof message === 'object'
            && message !== null
            && (message as { type?: unknown }).type === 'snapshot'
            && (message as WorkerSnapshotMessage).model!.step >= 1
        ));
        expect(snapshots).toHaveLength(2);
        expect(snapshots[1]?.confusionMatrix).toBeUndefined();
        expect(snapshots[1]?.multiclassConfusionMatrix).toBeUndefined();
        expect(snapshots[1]?.artifacts?.confusionMatrix).toBeUndefined();

        capture.dispatch({ type: 'stopTraining', protocolVersion: WORKER_PROTOCOL_VERSION });
        await flushMicrotasks();
    });

    it.each(['sampleCount', 'populationCount'] as const)(
        'rejects mismatched layer-statistics %s before publishing provenance',
        async (field) => {
            vi.useFakeTimers();
            const fixtures = await createScientificTrustFixtures();
            const capture = createCapturingPort();
            workerApi.setStreamPort(capture.port);
            await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
            workerApi.updateDemand({
                ...DEFAULT_DEMAND,
                needDecisionBoundary: false,
                needNeuronGrids: false,
                needLayerStats: true,
                needActivationHistograms: false,
                needConfusionMatrix: false,
            });
            const original = Network.prototype.computeLayerStatistics;
            vi.spyOn(Network.prototype, 'computeLayerStatistics').mockImplementation(function (
                this: Network,
                inputs: Parameters<Network['computeLayerStatistics']>[0],
                maxSamples?: number,
            ) {
                const result = original.call(this, inputs, maxSamples);
                return { ...result, [field]: result[field] + 1 };
            });

            capture.dispatch({ type: 'startTraining', protocolVersion: WORKER_PROTOCOL_VERSION, stepsPerFrame: 1 });
            await flushMicrotasks();
            await vi.advanceTimersByTimeAsync(20);

            expect(snapshotMessages(capture.messages)).toHaveLength(0);
            expect(capture.messages).toContainEqual(expect.objectContaining({
                type: 'worker-error',
                source: 'runtime',
                code: 'runtime-failure',
                message: 'Layer statistics sample basis does not match the training population.',
            }));
        },
    );

    it('wraps the shuffle seed for the maximum allowed uint32 data seed', async () => {
        const fixtures = await createScientificTrustFixtures();
        const prepared = await prepareExperimentDocument({
            ...fixtures.prepared.document,
            recipe: {
                ...fixtures.prepared.document.recipe,
                data: {
                    ...fixtures.prepared.document.recipe.data,
                    seed: 0xffff_ffff,
                },
            },
        });
        if (!prepared.ok) throw new Error('maximum uint32 seed must prepare');

        const initialized = await workerApi.initializeExperimentV2(
            requestForPrepared(prepared.value),
        );
        const stepped = await workerApi.stepExperimentV2(1);

        expect(initialized.evidence.latestEvaluation?.model.revision).toBe(0);
        expect(stepped.evidence.liveSignal?.model).toMatchObject({
            generationId: initialized.runId,
            revision: 1,
            step: 1,
        });
    });

    it('streams structured current-generation errors without failed evidence', async () => {
        const fixtures = await createScientificTrustFixtures();
        const capture = createCapturingPort();
        workerApi.setStreamPort(capture.port);
        const initialized = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const before = workerApi.getMetricHistoryV2();

        await expect(workerApi.forceEvaluationV2('cadence' as never))
            .rejects.toThrow('Unsupported forced V2 evaluation trigger');

        expect(workerApi.getMetricHistoryV2()).toEqual(before);
        expect(capture.messages.at(-1)).toMatchObject({
            type: 'worker-error',
            protocolVersion: 2,
            requestId: null,
            generationId: initialized.runId,
            code: 'evaluation-failed',
            source: 'evaluation',
        });

        await expect(workerApi.initializeExperimentV2(
            withFreshId(fixtures.forged.datasetKey),
        )).rejects.toMatchObject({ code: 'identity-mismatch' });
        expect(capture.messages.at(-1)).toMatchObject({
            type: 'worker-error',
            generationId: null,
            code: 'identity-mismatch',
            source: 'preparation',
        });
        expect(workerApi.getMetricHistoryV2()).toEqual(before);
    });

    it.each([11, 1_000_000])(
        'rejects %i manual steps before mutation or message flooding',
        async (iterations) => {
            const fixtures = await createScientificTrustFixtures();
            const capture = createCapturingPort();
            workerApi.setStreamPort(capture.port);
            await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
            const before = workerApi.getMetricHistoryV2();
            const beforeMessages = capture.messages.length;

            await expect(workerApi.stepExperimentV2(iterations)).rejects.toThrow('from 1 to 10');

            expect(workerApi.getMetricHistoryV2()).toEqual(before);
            expect(capture.messages.length - beforeMessages).toBeLessThanOrEqual(1);
        },
    );

    it('orders a V2 step after an earlier delayed initialization', async () => {
        const fixtures = await createScientificTrustFixtures();
        const active = await workerApi.initializeExperimentV2(withFreshId(fixtures.request));
        const preparation = deferred<SchemaResult<PreparedExperimentDocumentV2>>();
        const prepare = vi.fn(() => preparation.promise);
        setV2PrepareForTests(prepare);
        const allocationsBefore = getV2AllocationCountForTests();

        try {
            const pending = workerApi.initializeExperimentV2(withFreshId(fixtures.request));
            await vi.waitFor(() => expect(prepare).toHaveBeenCalledTimes(1));
            const stepped = workerApi.stepExperimentV2(1);
            preparation.resolve({ ok: true, value: fixtures.prepared });

            const initialized = await pending;
            const steppedResult = await stepped;
            expect(getV2AllocationCountForTests()).toBe(allocationsBefore + 1);
            expect(initialized.runId).toBe(active.runId + 1);
            expect(steppedResult.runId).toBe(initialized.runId);
            expect(workerApi.getMetricHistoryV2().trendHistory.at(-1)?.model).toEqual(
                steppedResult.evidence.liveSignal?.model,
            );
            expect(workerApi.getMetricHistoryV2().evaluationHistory.at(-1)?.model.generationId)
                .toBe(initialized.runId);
        } finally {
            setV2PrepareForTests();
        }
    });

});
