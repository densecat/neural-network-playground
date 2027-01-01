import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import type { NetworkConfig, NetworkSnapshot } from '@nn-playground/engine';
import {
    type ArtifactBasis,
    DEFAULT_DATA,
    DEFAULT_DEMAND,
    GRID_SIZE,
    DEFAULT_NETWORK,
    type EvaluationTrigger,
    type WorkerEvidenceMessageV2,
    type WorkerArtifactProvenanceV2,
    type WorkerExperimentRequestV2,
    decodeExperimentUrl,
    encodeExperimentUrl,
    prepareExperimentDocument,
} from '@nn-playground/shared';
import type { WorkerToMainMessage } from '@nn-playground/shared';
import { usePlaygroundStore } from '../store/usePlaygroundStore.ts';
import { setHiddenLayers, setSampleCount } from '../store/recipeEdits.ts';
import { useTrainingStore } from '../store/useTrainingStore.ts';
import { getFrameBuffer, getFrameVersions, resetFrameBuffer, updateFrameBuffer } from '../worker/frameBuffer.ts';
import type { WorkerDatasetPointsV2 } from '../worker/training.worker.ts';
import {
    createScientificTrustFixtures,
    type ScientificTrustFixtures,
} from '../test/scientificTrustFixtures.ts';

const bridge = vi.hoisted(() => {
    const workerApi = {
        initializeExperimentV2: vi.fn(),
        resetExperimentV2: vi.fn(),
        stepExperimentV2: vi.fn(),
        captureCheckpointV2: vi.fn(),
        restoreCheckpointV2: vi.fn(),
        branchCheckpointV2: vi.fn(),
        getCheckpointTimeline: vi.fn(),
        getDatasetPointsV2: vi.fn(),
        updateDemand: vi.fn(),
        setStreamPort: vi.fn(),
        setWebGpuEnabled: vi.fn(),
    };

    return {
        workerApi,
        setupStreamChannel: vi.fn(),
        postStreamCommand: vi.fn(),
        startRenderLoop: vi.fn(),
        stopRenderLoop: vi.fn(),
        onSnapshot: vi.fn(),
        newRunTo: vi.fn(),
        discardPendingSnapshot: vi.fn(),
        terminateWorker: vi.fn(),
        emitE2EWorkerError: vi.fn(),
    };
});

vi.mock('../worker/workerBridge.ts', () => ({
    getWorkerApi: async () => bridge.workerApi,
    setupStreamChannel: bridge.setupStreamChannel,
    postStreamCommand: bridge.postStreamCommand,
    startRenderLoop: bridge.startRenderLoop,
    stopRenderLoop: bridge.stopRenderLoop,
    onSnapshot: bridge.onSnapshot,
    newRunTo: bridge.newRunTo,
    discardPendingSnapshot: bridge.discardPendingSnapshot,
    terminateWorker: bridge.terminateWorker,
    emitE2EWorkerError: bridge.emitE2EWorkerError,
}));

const faults = vi.hoisted(() => ({
    consumeE2EWorkerFault: vi.fn(),
    E2E_WORKER_FAULT_MESSAGE: 'Injected E2E worker startup failure.',
}));

vi.mock('../testing/e2eFaults.ts', () => faults);

import { useTraining } from './useTraining.ts';

const INITIAL_ACCESS = usePlaygroundStore.getState().access;
if (INITIAL_ACCESS.status !== 'ready') throw new Error('missing initial prepared fixture');
const INITIAL_PREPARED = INITIAL_ACCESS.prepared;
let fixtures: ScientificTrustFixtures;

beforeAll(async () => {
    fixtures = await createScientificTrustFixtures();
});

function makeSnapshot(
    step: number,
    network: NetworkConfig = { ...DEFAULT_NETWORK, inputSize: 2 },
): NetworkSnapshot {
    const layerSizes = [network.inputSize, ...network.hiddenLayers, network.outputSize];
    const weights = layerSizes.slice(1).map((fanOut, layerIndex) => (
        Array.from({ length: fanOut }, (_, neuronIndex) => (
            Array.from(
                { length: layerSizes[layerIndex] },
                (_, inputIndex) => 0.01 * (1 + layerIndex + neuronIndex + inputIndex),
            )
        ))
    ));
    const biases = layerSizes.slice(1).map((fanOut) => Array.from({ length: fanOut }, () => 0.05));
    const gridPointCount = GRID_SIZE * GRID_SIZE;
    const neuronCount = layerSizes.slice(1).reduce((sum, size) => sum + size, 0);
    return {
        step,
        epoch: Math.floor(step / 10),
        weights,
        biases,
        trainMetrics: { loss: 0.4 - step * 0.01, accuracy: 0.7 },
        testMetrics: { loss: 0.5 - step * 0.01, accuracy: 0.6 },
        outputGrid: new Float32Array(gridPointCount).fill(0.2),
        gridSize: GRID_SIZE,
        neuronGrids: new Float32Array(neuronCount * gridPointCount).fill(0.4),
    };
}

function makeEvidence(
    generationId: number,
    evaluationId: number,
    step: number,
    trigger: EvaluationTrigger,
    prepared: typeof INITIAL_PREPARED = INITIAL_PREPARED,
    revision: number = step,
): WorkerEvidenceMessageV2 {
    if (!prepared) throw new Error('missing prepared fixture');
    const model = { generationId, revision, step, epoch: Math.floor(step / 10) };
    const trainDataLoss = Math.max(0.05, 0.4 - step * 0.001);
    const sampleCount = prepared.compiled.data.sampleCount;
    const trainCount = Math.min(sampleCount - 1, Math.max(
        1,
        Math.floor(sampleCount * prepared.compiled.data.trainFraction),
    ));
    const testCount = sampleCount - trainCount;
    const valuesFor = (count: number) => {
        if (prepared.compiled.task.kind === 'regression') return { dataLoss: trainDataLoss };
        if (prepared.compiled.task.kind === 'binary-classification') return {
            dataLoss: trainDataLoss,
            accuracy: 1,
            confusionMatrix: { tp: count, tn: 0, fp: 0, fn: 0 },
        };
        const first = Math.floor(count / 3);
        const second = Math.floor((count - first) / 2);
        const third = count - first - second;
        return {
            dataLoss: trainDataLoss,
            accuracy: 1,
            confusionMatrix: {
                classCount: 3 as const,
                classLabels: [0, 1, 2] as const,
                counts: [first, 0, 0, 0, second, 0, 0, 0, third] as const,
            },
        };
    };
    const dataset = {
        generatorVersion: 2,
        datasetKey: prepared.identities.datasetKey,
        trainCount,
        testCount,
    };
    return {
        type: 'evidence',
        protocolVersion: 2,
        liveSignal: {
            ...fixtures.liveSignal,
            model,
            basis: { ...fixtures.liveSignal.basis, throughStep: step },
            dataset,
            objectiveKey: prepared.identities.objectiveKey,
            dataLoss: trainDataLoss,
        },
        latestEvaluation: {
            ...fixtures.evaluation,
            evaluationId,
            trigger,
            model,
            dataset,
            objectiveKey: prepared.identities.objectiveKey,
            train: {
                ...fixtures.evaluation.train,
                basis: { kind: 'full-split', split: 'train', sampleCount: trainCount, populationCount: trainCount },
                values: valuesFor(trainCount),
            },
            test: {
                ...fixtures.evaluation.test,
                basis: { kind: 'full-split', split: 'test', sampleCount: testCount, populationCount: testCount },
                values: { ...valuesFor(testCount), dataLoss: trainDataLoss + 0.1 },
            },
            objective: {
                regularizationPenalty: 0,
                trainTotalObjective: trainDataLoss,
            },
        },
    };
}

function makeV2Result(
    runId: number,
    step: number,
    evaluationId = 1,
    trigger: EvaluationTrigger = evaluationId === 1 ? 'initial' : 'manual-step',
    snapshot: NetworkSnapshot = makeSnapshot(step),
    prepared: typeof INITIAL_PREPARED = INITIAL_PREPARED,
    revision: number = step,
) {
    if (!prepared) throw new Error('missing prepared fixture');
    snapshot = { ...snapshot };
    const baseEvidence = makeEvidence(runId, evaluationId, step, trigger, prepared, revision);
    const snapshotConfusion = snapshot.testMetrics.confusionMatrix
        ?? snapshot.testMetrics.multiclassConfusionMatrix;
    let evidence: WorkerEvidenceMessageV2 = snapshotConfusion === undefined
        ? baseEvidence
        : {
            ...baseEvidence,
            latestEvaluation: {
                ...baseEvidence.latestEvaluation!,
                test: {
                    ...baseEvidence.latestEvaluation!.test,
                    values: {
                        ...baseEvidence.latestEvaluation!.test.values,
                        confusionMatrix: snapshotConfusion,
                    },
                },
            },
        };
    if (trigger === 'initial' || trigger === 'restore') {
        evidence = {
            type: 'evidence',
            protocolVersion: 2,
            latestEvaluation: evidence.latestEvaluation!,
        };
    }
    const evaluation = evidence.latestEvaluation!;
    const currentProvenance = (basis: ArtifactBasis) => ({
        model: evaluation.model,
        dataset: evaluation.dataset,
        objectiveKey: evaluation.objectiveKey,
        basis,
    });
    const artifacts: WorkerArtifactProvenanceV2 = {
        ...(snapshot.outputGrid.length > 0 || snapshot.multiclassBoundary !== undefined
            ? {
                decisionBoundary: currentProvenance({
                    kind: 'prediction-grid',
                    pointCount: snapshot.gridSize * snapshot.gridSize,
                    domain: [-1, 1, -1, 1],
                }),
            }
            : {}),
        ...(snapshot.neuronGrids !== undefined && snapshot.neuronGrids.length > 0
            ? {
                neuronGrids: currentProvenance({
                    kind: 'prediction-grid',
                    pointCount: snapshot.gridSize * snapshot.gridSize,
                    domain: [-1, 1, -1, 1],
                }),
            }
            : {}),
        ...(snapshot.layerStats !== undefined
            ? {
                activationStatistics: currentProvenance({
                    kind: 'bounded-sample',
                    split: 'train',
                    sampleCount: Math.min(128, evaluation.dataset.trainCount),
                    populationCount: evaluation.dataset.trainCount,
                }),
            }
            : {}),
        ...(snapshot.activationHistograms !== undefined
            ? {
                activationHistogram: currentProvenance({
                    kind: 'bounded-sample',
                    split: 'train',
                    sampleCount: Math.min(128, evaluation.dataset.trainCount),
                    populationCount: evaluation.dataset.trainCount,
                }),
            }
            : {}),
        ...(snapshot.testMetrics.confusionMatrix !== undefined
            || snapshot.testMetrics.multiclassConfusionMatrix !== undefined
            ? { confusionMatrix: currentProvenance(evaluation.test.basis) }
            : {}),
    };
    return {
        snapshot,
        runId,
        evidence,
        identities: prepared.identities,
        checkpointTimeline: {
            checkpoints: [
                {
                    id: 1,
                    step: 0,
                    epoch: 0,
                    trainDataLoss: 0.4,
                    testDataLoss: 0.5,
                    label: 'Step 0',
                },
            ],
            maxCheckpoints: 8,
            evictedCount: 0,
            liveCheckpointId: 1,
            restoredCheckpointId: trigger === 'restore' ? 1 : null,
        },
        ...(Object.keys(artifacts).length === 0 ? {} : { artifacts }),
        ...(snapshot.layerStats === undefined ? {} : { layerStatsGradientRevision: step }),
    };
}

async function makeV2ResultForRequest(
    runId: number,
    request: WorkerExperimentRequestV2,
) {
    const prepared = await prepareExperimentDocument(request.document);
    if (!prepared.ok) throw new Error('test worker request must prepare');
    return makeV2Result(
        runId,
        0,
        1,
        'initial',
        makeSnapshot(0, prepared.value.compiled.network),
        prepared.value,
    );
}

function withActivationHistograms(snapshot: NetworkSnapshot): NetworkSnapshot {
    const sampleCount = Math.min(128, fixtures.evaluation.train.basis.sampleCount);
    const layerSizes = DEFAULT_NETWORK.hiddenLayers.concat(DEFAULT_NETWORK.outputSize);
    const layers = layerSizes.map(
        (layerSize, layerIndex) => ({
            layerIndex,
            binCount: 12,
            binStart: -1,
            binWidth: 1 / 6,
            minActivation: -0.5,
            maxActivation: 0.8,
            totalCount: sampleCount * layerSize,
            nearZeroCount: 1,
            saturatedCount: 2,
        }),
    );
    return {
        ...snapshot,
        activationHistograms: {
            bins: Float32Array.from(layers.flatMap((layer) => (
                [layer.totalCount, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            ))),
            layers,
        },
    };
}

function withConfusionMatrix(snapshot: NetworkSnapshot): NetworkSnapshot {
    const testCount = fixtures.evaluation.test.basis.sampleCount;
    return {
        ...snapshot,
        testMetrics: {
            ...snapshot.testMetrics,
            confusionMatrix: { tp: testCount, tn: 0, fp: 0, fn: 0 },
        },
    };
}

function deferred<T>() {
    let resolve!: (value: T) => void;
    let reject!: (reason?: unknown) => void;
    const promise = new Promise<T>((res, rej) => {
        resolve = res;
        reject = rej;
    });
    return { promise, resolve, reject };
}

function currentEvidenceStep(): number | null {
    const state = useTrainingStore.getState();
    return state.latestLiveSignal?.model.step
        ?? state.latestEvaluation?.model.step
        ?? null;
}

function makeDatasetPoints(runId: number): WorkerDatasetPointsV2 {
    const dataset = useTrainingStore.getState().latestEvaluation?.dataset;
    if (!dataset) throw new Error('expected committed dataset identity');
    return {
        runId,
        dataset,
        trainPoints: Array.from({ length: dataset.trainCount }, () => ({ x: 0, y: 1, label: 1 })),
        testPoints: Array.from({ length: dataset.testCount }, () => ({ x: 1, y: 0, label: 0 })),
    };
}

function resetStores(): void {
    window.history.replaceState(null, '', '/');
    resetFrameBuffer();

    usePlaygroundStore.setState({
        access: { status: 'ready', prepared: INITIAL_PREPARED },
        preparation: { status: 'ready', requestId: 0, issues: [] },
        urlSyncNotice: null,
        featuresUI: { webgpuGrid: true },
        demand: { ...DEFAULT_DEMAND },
    });

    useTrainingStore.getState().resetEvidence();
    useTrainingStore.setState({
        status: 'idle',
        trainedRecipe: null,
        trainedRecipeFingerprint: null,
        trainedRecipeRecordedAt: null,
        trainedRecipeSource: null,
        frameVersion: 0,
        outputGridVersion: 0,
        neuronGridsVersion: 0,
        paramsVersion: 0,
        layerStatsVersion: 0,
        confusionMatrixVersion: 0,
        activationHistogramsVersion: 0,
        multiclassBoundaryVersion: 0,
        trainPoints: [],
        testPoints: [],
        stepsPerFrame: 5,
        dataConfigLoading: false,
        networkConfigLoading: false,
        featuresConfigLoading: false,
        trainingConfigLoading: false,
        presetConfigLoading: false,
        pendingConfigSource: null,
        configError: null,
        configErrorSource: null,
        configSyncNonce: 0,
        workerError: null,
        pauseReason: null,
        checkpointTimeline: {
            checkpoints: [],
            maxCheckpoints: 8,
            evictedCount: 0,
            liveCheckpointId: null,
            restoredCheckpointId: null,
        },
    });
}

function getStreamHandler(): (msg: WorkerToMainMessage) => void {
    const handler = bridge.onSnapshot.mock.calls[0]?.[0] as ((msg: WorkerToMainMessage) => void) | undefined;
    expect(handler).toBeTypeOf('function');
    return handler!;
}

describe('useTraining', () => {
    beforeEach(() => {
        vi.clearAllMocks();
        resetStores();

        bridge.workerApi.initializeExperimentV2
            .mockReset()
            .mockImplementation(async (request: WorkerExperimentRequestV2) => (
                makeV2ResultForRequest(
                    (useTrainingStore.getState().evidenceGenerationId ?? 0) + 1,
                    request,
                )
            ));
        bridge.workerApi.resetExperimentV2.mockReset().mockImplementation(() => {
            const access = usePlaygroundStore.getState().access;
            if (access.status !== 'ready') throw new Error('reset test requires prepared experiment');
            const prepared = access.prepared;
            return makeV2Result(
                (useTrainingStore.getState().evidenceGenerationId ?? 0) + 1,
                0,
                1,
                'initial',
                makeSnapshot(0, prepared.compiled.network),
                prepared,
            );
        });
        bridge.workerApi.stepExperimentV2.mockReset().mockResolvedValue(makeV2Result(1, 4, 2));
        bridge.workerApi.restoreCheckpointV2.mockReset().mockImplementation(() => {
            const state = useTrainingStore.getState();
            const access = usePlaygroundStore.getState().access;
            const generation = state.evidenceGenerationId ?? 1;
            const revision = (state.latestLiveSignal?.model.revision
                ?? state.latestEvaluation?.model.revision
                ?? 0) + 1;
            return makeV2Result(
                generation,
                0,
                (state.latestEvaluation?.evaluationId ?? 1) + 1,
                'restore',
                makeSnapshot(0),
                access.status === 'ready'
                    ? access.prepared
                    : undefined,
                revision,
            );
        });
        bridge.workerApi.getCheckpointTimeline.mockResolvedValue({
            checkpoints: [],
            maxCheckpoints: 8,
            evictedCount: 0,
            liveCheckpointId: null,
            restoredCheckpointId: null,
        });
        bridge.workerApi.getDatasetPointsV2.mockReset().mockImplementation(makeDatasetPoints);
        bridge.workerApi.updateDemand.mockResolvedValue(undefined);
        bridge.workerApi.setWebGpuEnabled.mockResolvedValue(undefined);
        bridge.setupStreamChannel.mockResolvedValue(undefined);
        bridge.onSnapshot.mockReturnValue(() => {});
        bridge.discardPendingSnapshot.mockReturnValue(true);
        faults.consumeE2EWorkerFault.mockReset().mockReturnValue(null);
        bridge.emitE2EWorkerError.mockReset().mockReturnValue(true);
    });

    afterEach(() => {
        vi.unstubAllEnvs();
    });

    it('keeps a consumed E2E startup fault sticky across StrictMode effect replay', async () => {
        // The hook only consults the fault helper in builds with VITE_E2E_FAULTS=1.
        vi.stubEnv('VITE_E2E_FAULTS', '1');
        let subscribed: ((message: WorkerToMainMessage) => void) | null = null;
        const subscriptions: Array<(message: WorkerToMainMessage) => void> = [];
        const lifecycle: string[] = [];
        let faultCalls = 0;
        bridge.onSnapshot.mockImplementation((callback: (message: WorkerToMainMessage) => void) => {
            subscriptions.push(callback);
            lifecycle.push('subscribe');
            subscribed = callback;
            return () => {
                lifecycle.push('unsubscribe');
                if (subscribed === callback) subscribed = null;
            };
        });
        faults.consumeE2EWorkerFault.mockImplementation(() => (
            faultCalls++ === 0 ? 'startup-once' : null
        ));
        bridge.emitE2EWorkerError.mockImplementation((message: string) => {
            lifecycle.push('emit');
            subscribed?.({ type: 'error', protocolVersion: 2, runId: 0, message });
            return subscribed !== null;
        });
        renderHook(() => useTraining(), { reactStrictMode: true });

        await waitFor(() => expect(subscriptions).toHaveLength(2));
        expect(faults.consumeE2EWorkerFault).toHaveBeenCalledTimes(1);
        await waitFor(() => expect(bridge.emitE2EWorkerError).toHaveBeenCalledTimes(1));
        expect(lifecycle).toEqual(['subscribe', 'unsubscribe', 'subscribe', 'emit']);
        expect(subscribed).toBe(subscriptions[1]);
        expect(bridge.workerApi.initializeExperimentV2).not.toHaveBeenCalled();
        expect(useTrainingStore.getState().workerError)
            .toBe('Injected E2E worker startup failure.');
        await Promise.resolve();
        expect(bridge.workerApi.initializeExperimentV2).not.toHaveBeenCalled();
    });

    it('initializes the worker and hydrates runtime state on mount', async () => {
        const hydratedSplits: Array<[number, number]> = [];
        const unsubscribe = useTrainingStore.subscribe(({ trainPoints, testPoints }) => {
            if (trainPoints.length || testPoints.length) {
                hydratedSplits.push([trainPoints.length, testPoints.length]);
            }
        });
        renderHook(() => useTraining());

        await waitFor(() => expect(bridge.workerApi.initializeExperimentV2).toHaveBeenCalledTimes(1));
        await waitFor(() => expect(useTrainingStore.getState().datasetStatus).toBe('ready'));
        unsubscribe();

        expect(bridge.newRunTo).toHaveBeenCalledWith(1);
        expect(bridge.setupStreamChannel).toHaveBeenCalledTimes(1);
        expect(bridge.workerApi.updateDemand).toHaveBeenCalledWith(DEFAULT_DEMAND);
        expect(bridge.workerApi.setWebGpuEnabled).toHaveBeenCalledWith(true);
        const { trainPoints, testPoints, dataset } = makeDatasetPoints(1);
        expect(useTrainingStore.getState().trainPoints).toEqual(trainPoints);
        expect(useTrainingStore.getState().testPoints).toEqual(testPoints);
        expect(hydratedSplits).toEqual([[dataset.trainCount, dataset.testCount]]);
        expect(bridge.workerApi.getDatasetPointsV2).toHaveBeenCalledExactlyOnceWith(1, dataset.datasetKey);
        expect(useTrainingStore.getState().paramsVersion).toBeGreaterThan(0);
        expect(useTrainingStore.getState().trainedRecipe?.task.dataset).toBe(DEFAULT_DATA.dataset);
        expect(useTrainingStore.getState().trainedRecipeFingerprint)
            .toBe(INITIAL_PREPARED?.identities.recipeFingerprint);
        expect(useTrainingStore.getState().trainedRecipeSource).toBe('initialize');
        const request = bridge.workerApi.initializeExperimentV2.mock.calls[0]![0] as WorkerExperimentRequestV2;
        expect(request).toEqual({
            type: 'initialize-experiment',
            protocolVersion: 2,
            requestId: 1,
            document: INITIAL_PREPARED!.document,
            claimedIdentities: INITIAL_PREPARED!.identities,
        });
    });

    it('does not initialize training when strict URL initialization has no prepared document', async () => {
        usePlaygroundStore.setState({
            access: {
                status: 'incompatible',
                prepared: null,
                source: { kind: 'url', rawHash: '#d=xor' },
                issues: [{
                    code: 'legacy-state',
                    path: '$',
                    message: 'legacy URL',
                }],
            },
            preparation: {
                status: 'error',
                requestId: 0,
                issues: [{
                    code: 'legacy-state',
                    path: '$',
                    message: 'legacy URL',
                }],
            },
        });

        renderHook(() => useTraining());

        await waitFor(() => expect(useTrainingStore.getState().workerError)
            .toMatch(/shared experiment URL is incompatible with version 2/i));
        expect(bridge.workerApi.initializeExperimentV2).not.toHaveBeenCalled();
        expect(useTrainingStore.getState().status).toBe('paused');
        expect(useTrainingStore.getState().pauseReason).toBe('error');
    });

    it('starts a fresh generation when a saved recipe path replaces even an identical document', async () => {
        renderHook(() => useTraining());
        await waitFor(() => expect(useTrainingStore.getState().evidenceGenerationId).toBe(1));
        const beforeAccess = usePlaygroundStore.getState().access;
        if (beforeAccess.status !== 'ready') throw new Error('expected ready access');
        const before = beforeAccess.prepared;

        await act(async () => {
            const applied = await usePlaygroundStore.getState().replaceDocument({
                kind: 'nn-playground-experiment',
                schemaVersion: 2,
                recipe: before.document.recipe,
                view: before.document.view,
            });
            expect(applied.ok).toBe(true);
        });

        await waitFor(() => expect(bridge.workerApi.initializeExperimentV2).toHaveBeenCalledTimes(2));
        await waitFor(() => expect(useTrainingStore.getState().evidenceGenerationId).toBe(2));
        const appliedAccess = usePlaygroundStore.getState().access;
        if (appliedAccess.status !== 'ready') throw new Error('expected ready access');
        const appliedPrepared = appliedAccess.prepared;
        const request = (
            bridge.workerApi.initializeExperimentV2.mock.calls[1]![0]
        ) as unknown as WorkerExperimentRequestV2;
        expect(appliedPrepared).not.toBe(before);
        expect(request.document).toBe(appliedPrepared.document);
        expect(request.claimedIdentities).toBe(appliedPrepared.identities);
        expect(bridge.newRunTo).toHaveBeenLastCalledWith(2);
        expect(useTrainingStore.getState().trainedRecipeSource).toBe('config-sync');
    });

    it.each(['running', 'paused'] as const)('preserves a %s run across both display edits', async (status) => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(useTrainingStore.getState().datasetStatus).toBe('ready'));
        await act(() => result.current.step());
        act(() => result.current.play());
        if (status === 'paused') {
            act(() => result.current.pause());
            act(() => getStreamHandler()({ type: 'status', protocolVersion: 2, runId: 1, status: 'paused' }));
        }
        const before = useTrainingStore.getState();
        expect(before.status).toBe(status);
        expect(currentEvidenceStep()).toBe(4);
        bridge.postStreamCommand.mockClear();

        await act(async () => {
            const store = usePlaygroundStore.getState();
            await store.editView((view) => ({ ...view, showTestData: true }));
            await store.editView((view) => ({ ...view, discretizeOutput: true }));
        });

        const after = useTrainingStore.getState();
        expect(after.status).toBe(status);
        expect(after.evidenceGenerationId).toBe(before.evidenceGenerationId);
        expect(after.checkpointTimeline).toBe(before.checkpointTimeline);
        expect(after.latestEvaluation).toBe(before.latestEvaluation);
        expect(after.evaluationHistoryVersion).toBe(before.evaluationHistoryVersion);
        expect(after.trainingTrendVersion).toBe(before.trainingTrendVersion);
        expect(after.trainPoints).toBe(before.trainPoints);
        expect(after.testPoints).toBe(before.testPoints);
        expect(bridge.workerApi.initializeExperimentV2).toHaveBeenCalledTimes(1);
        expect(bridge.workerApi.getDatasetPointsV2).toHaveBeenCalledTimes(1);
        expect(bridge.postStreamCommand).not.toHaveBeenCalled();
    });

    it('hydrates fresh worker snapshots in the existing store update order', async () => {
        const callOrder: string[] = [];
        const original = useTrainingStore.getState();
        useTrainingStore.setState({
            prepareEvidenceReplacement: (evidence) => {
                callOrder.push('prepareEvidenceReplacement');
                return original.prepareEvidenceReplacement(evidence);
            },
            commitEvidenceReplacement: (prepared) => {
                callOrder.push('commitEvidenceReplacement');
                original.commitEvidenceReplacement(prepared);
            },
            setFrameVersions: (versions) => {
                callOrder.push('setFrameVersions');
                original.setFrameVersions(versions);
            },
        });

        renderHook(() => useTraining());

        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        expect(callOrder).toEqual([
            'prepareEvidenceReplacement',
            'commitEvidenceReplacement',
            'setFrameVersions',
        ]);
    });

    it('stores worker-authored direct V2 artifacts with provenance during initialization', async () => {
        bridge.workerApi.initializeExperimentV2.mockReset().mockResolvedValue(
            makeV2Result(
                1,
                0,
                1,
                'initial',
                withConfusionMatrix(withActivationHistograms(makeSnapshot(0))),
            ),
        );

        renderHook(() => useTraining());

        await waitFor(() => expect(currentEvidenceStep()).toBe(0));

        expect(getFrameBuffer().activationHistogramBins).toHaveLength(36);
        expect(Array.from(getFrameBuffer().activationHistogramBins ?? []).filter(
            (value) => value > 0,
        )).toEqual([512, 512, 128]);
        expect(getFrameBuffer().activationHistogramLayout?.layers).toHaveLength(3);
        expect(getFrameBuffer().activationHistogramProvenance?.model.generationId).toBe(1);
        expect(getFrameBuffer().outputGrid).toHaveLength(GRID_SIZE * GRID_SIZE);
        expect(getFrameBuffer().outputGrid?.every(
            (value) => Math.abs(value - 0.2) < 1e-6,
        )).toBe(true);
        expect(getFrameBuffer().decisionBoundaryProvenance?.model).toEqual(
            useTrainingStore.getState().latestEvaluation?.model,
        );
        expect(getFrameBuffer().confusionMatrix).toEqual({
            tp: fixtures.evaluation.test.basis.sampleCount,
            tn: 0,
            fp: 0,
            fn: 0,
        });
        expect(getFrameBuffer().confusionMatrixProvenance?.model).toEqual(
            useTrainingStore.getState().latestEvaluation?.model,
        );
    });

    it('clears stale multiclass boundary frames when applying a fresh direct snapshot', async () => {
        updateFrameBuffer({
            multiclassClassGrid: new Uint8Array([0, 1, 2, 1]),
            multiclassConfidenceGrid: new Float32Array([0.8, 0.7, 0.6, 0.5]),
            multiclassBoundaryLayout: {
                gridSize: 2,
                classCount: 3,
                classLabels: [0, 1, 2],
            },
        });
        const initialMulticlassVersion = getFrameBuffer().multiclassBoundaryVersion;
        const emptySnapshot = {
                ...makeSnapshot(0),
                outputGrid: new Float32Array(0),
                neuronGrids: undefined,
            };
        bridge.workerApi.initializeExperimentV2.mockReset().mockResolvedValue(
            makeV2Result(1, 0, 1, 'initial', emptySnapshot),
        );

        renderHook(() => useTraining());

        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        expect(getFrameBuffer().multiclassClassGrid).toBeNull();
        expect(getFrameBuffer().multiclassConfidenceGrid).toBeNull();
        expect(getFrameBuffer().multiclassBoundaryLayout).toBeNull();
        expect(getFrameBuffer().multiclassBoundaryVersion).toBe(initialMulticlassVersion + 1);
    });

    it('clears stale worker-authored multiclass confusion data when stepping through a direct snapshot', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const evaluation = useTrainingStore.getState().latestEvaluation!;

        updateFrameBuffer({
            multiclassConfusionMatrix: {
                classCount: 3,
                classLabels: [0, 1, 2],
                counts: [2, 1, 0, 0, 3, 1, 1, 0, 4],
            },
            confusionMatrixProvenance: {
                model: { ...evaluation.model, generationId: 100 },
                dataset: evaluation.dataset,
                objectiveKey: evaluation.objectiveKey,
                basis: evaluation.test.basis,
            },
        });
        const initialMulticlassConfusionVersion = getFrameBuffer().multiclassConfusionMatrixVersion;

        await act(async () => {
            await result.current.step();
        });

        expect(getFrameBuffer().multiclassConfusionMatrix).toBeNull();
        expect(getFrameBuffer().confusionMatrixProvenance).toBeNull();
        expect(getFrameBuffer().multiclassConfusionMatrixVersion).toBe(
            initialMulticlassConfusionVersion + 1,
        );
        expect('multiclassConfusionMatrixVersion' in getFrameVersions()).toBe(false);
    });

    it('does not churn multiclass confusion state when direct sync has no stale worker-authored data', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const initialMulticlassConfusionVersion = getFrameBuffer().multiclassConfusionMatrixVersion;

        await act(async () => {
            await result.current.step();
        });

        expect(getFrameBuffer().multiclassConfusionMatrix).toBeNull();
        expect(getFrameBuffer().multiclassConfusionMatrixVersion).toBe(initialMulticlassConfusionVersion);
        expect('multiclassConfusionMatrixVersion' in useTrainingStore.getState()).toBe(false);
    });

    it('applies a worker-authored multiclass boundary from a direct V2 step', async () => {
        const classGrid = new Uint8Array(GRID_SIZE * GRID_SIZE);
        const confidenceGrid = new Float32Array(GRID_SIZE * GRID_SIZE).fill(0.8);
        const directSnapshot: NetworkSnapshot = {
            ...makeSnapshot(2),
            outputGrid: new Float32Array(0),
            multiclassBoundary: {
                classGrid,
                confidenceGrid,
                gridSize: GRID_SIZE,
            },
        };
        bridge.workerApi.stepExperimentV2.mockResolvedValue(
            makeV2Result(1, 2, 2, 'manual-step', directSnapshot),
        );
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        await act(async () => {
            await result.current.step();
        });

        expect(getFrameBuffer().multiclassClassGrid).toEqual(classGrid);
        expect(getFrameBuffer().multiclassConfidenceGrid).toEqual(confidenceGrid);
        expect(getFrameBuffer().multiclassBoundaryLayout).toEqual({
            gridSize: GRID_SIZE,
            classCount: 3,
            classLabels: [0, 1, 2],
        });
        expect(getFrameBuffer().decisionBoundaryProvenance?.model).toEqual(
            useTrainingStore.getState().latestEvaluation?.model,
        );
        expect(getFrameBuffer().outputGrid).toBeNull();
    });

    it('clears stale worker-authored multiclass confusion data when resetting through a direct snapshot', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const evaluation = useTrainingStore.getState().latestEvaluation!;

        updateFrameBuffer({
            multiclassConfusionMatrix: {
                classCount: 3,
                classLabels: [0, 1, 2],
                counts: [1, 0, 0, 0, 1, 0, 0, 0, 1],
            },
            confusionMatrixProvenance: {
                model: evaluation.model,
                dataset: evaluation.dataset,
                objectiveKey: evaluation.objectiveKey,
                basis: evaluation.test.basis,
            },
        });
        const initialMulticlassConfusionVersion = getFrameBuffer().multiclassConfusionMatrixVersion;

        await act(async () => {
            await result.current.reset();
        });

        expect(getFrameBuffer().multiclassConfusionMatrix).toBeNull();
        expect(getFrameBuffer().confusionMatrixProvenance).toBeNull();
        expect(getFrameBuffer().multiclassConfusionMatrixVersion).toBe(
            initialMulticlassConfusionVersion + 1,
        );
    });

    it('retains same-generation activation histogram bytes and provenance on direct reuse', async () => {
        bridge.workerApi.initializeExperimentV2.mockReset().mockResolvedValue(
            makeV2Result(1, 0, 1, 'initial', withActivationHistograms(makeSnapshot(0))),
        );
        bridge.workerApi.stepExperimentV2.mockResolvedValue(makeV2Result(1, 2, 2));

        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));

        const histogramBins = getFrameBuffer().activationHistogramBins;
        const histogramProvenance = getFrameBuffer().activationHistogramProvenance;
        expect(histogramBins).toHaveLength(36);

        await act(async () => {
            await result.current.step();
        });

        expect(getFrameBuffer().activationHistogramBins).toBe(histogramBins);
        expect(getFrameBuffer().activationHistogramLayout?.layers).toHaveLength(3);
        expect(getFrameBuffer().activationHistogramProvenance).toBe(histogramProvenance);
        expect(currentEvidenceStep()).toBe(2);
    });

    it('rejects forged direct artifact provenance before publishing frame or React state', async () => {
        const forged = makeV2Result(1, 2, 2);
        forged.artifacts = {
            ...forged.artifacts,
            decisionBoundary: {
                ...forged.artifacts!.decisionBoundary!,
                model: {
                    ...forged.artifacts!.decisionBoundary!.model,
                    revision: 1,
                },
            },
        };
        bridge.workerApi.stepExperimentV2.mockResolvedValue(forged);

        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const beforeEvaluation = useTrainingStore.getState().latestEvaluation;
        const beforeLiveSignal = useTrainingStore.getState().latestLiveSignal;
        const beforeGrid = getFrameBuffer().outputGrid;
        const beforeProvenance = getFrameBuffer().decisionBoundaryProvenance;

        await act(async () => {
            await result.current.step();
        });

        expect(useTrainingStore.getState().workerError).toMatch(/provenance identity or basis mismatch/i);
        expect(useTrainingStore.getState().latestEvaluation).toBe(beforeEvaluation);
        expect(useTrainingStore.getState().latestLiveSignal).toBe(beforeLiveSignal);
        expect(getFrameBuffer().outputGrid).toBe(beforeGrid);
        expect(getFrameBuffer().decisionBoundaryProvenance).toBe(beforeProvenance);
    });

    it('rejects direct confusion bytes that differ from the latest paired evaluation', async () => {
        const valid = makeV2Result(
            1,
            2,
            2,
            'manual-step',
            withConfusionMatrix(makeSnapshot(2)),
        );
        const forged = {
            ...valid,
            snapshot: {
                ...valid.snapshot,
                testMetrics: {
                    ...valid.snapshot.testMetrics,
                    confusionMatrix: { tp: 999, tn: 0, fp: 0, fn: 0 },
                },
            },
        };
        bridge.workerApi.stepExperimentV2.mockResolvedValue(forged);

        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const beforeEvaluation = useTrainingStore.getState().latestEvaluation;
        const beforeLiveSignal = useTrainingStore.getState().latestLiveSignal;
        const beforeFrame = getFrameBuffer();

        await act(async () => {
            await result.current.step();
        });

        expect(useTrainingStore.getState().workerError).toMatch(/does not match latest paired evaluation/i);
        expect(useTrainingStore.getState().latestEvaluation).toBe(beforeEvaluation);
        expect(useTrainingStore.getState().latestLiveSignal).toBe(beforeLiveSignal);
        expect(getFrameBuffer().outputGrid).toBe(beforeFrame.outputGrid);
        expect(getFrameBuffer().confusionMatrix).toBe(beforeFrame.confusionMatrix);
    });

    it('rejects forged initialization artifacts and recovers on the next valid generation', async () => {
        renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const beforeEvaluation = useTrainingStore.getState().latestEvaluation;
        const beforeLiveSignal = useTrainingStore.getState().latestLiveSignal;
        const beforeFrame = getFrameBuffer();
        bridge.workerApi.initializeExperimentV2.mockImplementationOnce(async (
            request: WorkerExperimentRequestV2,
        ) => {
            const forged = await makeV2ResultForRequest(2, request);
            forged.artifacts = {
                ...forged.artifacts,
                decisionBoundary: {
                    ...forged.artifacts!.decisionBoundary!,
                    model: {
                        ...forged.artifacts!.decisionBoundary!.model,
                        revision: 1,
                    },
                },
            };
            return forged;
        });

        await act(async () => {
            useTrainingStore.getState().beginConfigChange('data');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setSampleCount(recipe, DEFAULT_DATA.numSamples + 1),
            );
            expect(edited.ok).toBe(true);
        });
        await waitFor(() => expect(useTrainingStore.getState().configError)
            .toMatch(/provenance identity or basis mismatch/i));

        expect(useTrainingStore.getState().evidenceGenerationId).toBe(1);
        expect(useTrainingStore.getState().latestEvaluation).toBe(beforeEvaluation);
        expect(useTrainingStore.getState().latestLiveSignal).toBe(beforeLiveSignal);
        expect(getFrameBuffer().outputGrid).toBe(beforeFrame.outputGrid);
        expect(getFrameBuffer().decisionBoundaryProvenance)
            .toBe(beforeFrame.decisionBoundaryProvenance);
        expect(bridge.newRunTo).toHaveBeenCalledTimes(1);
        expect(bridge.newRunTo).toHaveBeenLastCalledWith(1);

        bridge.workerApi.initializeExperimentV2.mockImplementationOnce(
            (request: WorkerExperimentRequestV2) => makeV2ResultForRequest(3, request),
        );
        act(() => {
            useTrainingStore.getState().retryConfigSync();
        });

        await waitFor(() => expect(useTrainingStore.getState().evidenceGenerationId).toBe(3));
        expect(useTrainingStore.getState().configError).toBeNull();
        expect(useTrainingStore.getState().latestEvaluation?.model.generationId).toBe(3);
        expect(currentEvidenceStep()).toBe(0);
        expect(getFrameBuffer().decisionBoundaryProvenance?.model.generationId).toBe(3);
        expect(bridge.newRunTo).toHaveBeenLastCalledWith(3);
        const recoveredAccess = usePlaygroundStore.getState().access;
        if (recoveredAccess.status !== 'ready') throw new Error('expected ready access');
        expect(useTrainingStore.getState().trainedRecipeFingerprint)
            .toBe(recoveredAccess.prepared.identities.recipeFingerprint);
        expect(useTrainingStore.getState().trainedRecipeSource).toBe('config-sync');
    });

    it('keeps the last Play requested while a manual pause is awaiting its acknowledgement', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        act(() => {
            result.current.play();
            result.current.pause();
            result.current.play();
            result.current.play();
        });
        expect(bridge.startRenderLoop).toHaveBeenCalledTimes(1);
        await act(async () => getStreamHandler()({
            type: 'status', protocolVersion: 2, runId: 1, status: 'paused',
        }));
        expect(bridge.startRenderLoop).toHaveBeenCalledTimes(2);
        expect(useTrainingStore.getState().status).toBe('running');
        expect(useTrainingStore.getState().pauseReason).toBeNull();
    });

    it('installs a same-run visual fence once a validated direct Step commits', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        bridge.workerApi.stepExperimentV2.mockResolvedValueOnce(makeV2Result(1, 1, 2));
        await act(() => result.current.step());
        expect(currentEvidenceStep()).toBe(1);
        expect(bridge.discardPendingSnapshot).toHaveBeenCalledWith(1, 1, 'step');
    });

    it('starts and stops the streaming training loop', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));

        act(() => {
            result.current.play();
        });

        expect(useTrainingStore.getState().status).toBe('running');
        expect(bridge.startRenderLoop).toHaveBeenCalledTimes(1);
        expect(bridge.postStreamCommand).toHaveBeenCalledWith({
            type: 'startTraining',
            protocolVersion: 2,
            stepsPerFrame: 5,
        });

        act(() => {
            result.current.pause();
        });

        expect(useTrainingStore.getState().status).toBe('paused');
        expect(useTrainingStore.getState().pauseReason).toBe('manual');
        expect(bridge.stopRenderLoop).toHaveBeenCalledTimes(1);
        expect(bridge.postStreamCommand).toHaveBeenCalledWith({ type: 'stopTraining', protocolVersion: 2 });

        act(() => getStreamHandler()({ type: 'status', protocolVersion: 2, runId: 1, status: 'paused' }));
        act(() => {
            result.current.play();
        });

        expect(useTrainingStore.getState().pauseReason).toBeNull();
    });

    it('replaces a stale checkpoint selection from the authoritative pause acknowledgement', async () => {
        renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const staleCheckpoint = {
            id: 900,
            step: 4_500,
            epoch: 0,
            trainDataLoss: 0.2,
            testDataLoss: 0.3,
            label: 'Step 4500',
        };
        const authoritativeCheckpoint = {
            id: 910,
            step: 4_550,
            epoch: 0,
            trainDataLoss: 0.1,
            testDataLoss: 0.2,
            label: 'Step 4550',
        };
        useTrainingStore.setState({
            checkpointTimeline: {
                checkpoints: [staleCheckpoint],
                maxCheckpoints: 8,
                evictedCount: 892,
                liveCheckpointId: staleCheckpoint.id,
                restoredCheckpointId: null,
            },
        });

        act(() => getStreamHandler()({
            type: 'status',
            protocolVersion: 2,
            runId: 1,
            status: 'paused',
            checkpointTimeline: {
                checkpoints: [authoritativeCheckpoint],
                maxCheckpoints: 8,
                evictedCount: 902,
                liveCheckpointId: authoritativeCheckpoint.id,
                restoredCheckpointId: null,
            },
        }));

        expect(useTrainingStore.getState().checkpointTimeline).toEqual({
            checkpoints: [authoritativeCheckpoint],
            maxCheckpoints: 8,
            evictedCount: 902,
            liveCheckpointId: authoritativeCheckpoint.id,
            restoredCheckpointId: null,
        });
    });

    it('does not pause when training is not running', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        bridge.stopRenderLoop.mockClear();
        bridge.postStreamCommand.mockClear();

        act(() => {
            result.current.pause();
        });

        expect(useTrainingStore.getState().status).toBe('idle');
        expect(useTrainingStore.getState().pauseReason).toBeNull();
        expect(bridge.stopRenderLoop).not.toHaveBeenCalled();
        expect(bridge.postStreamCommand).not.toHaveBeenCalled();
    });

    it('awaits the pause acknowledgement before a manual step from running', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        act(() => result.current.play());
        bridge.workerApi.stepExperimentV2.mockClear();
        bridge.postStreamCommand.mockClear();

        let stepPromise!: Promise<void>;
        act(() => {
            stepPromise = result.current.step();
        });
        expect(bridge.postStreamCommand).toHaveBeenCalledWith({ type: 'stopTraining', protocolVersion: 2 });
        expect(bridge.workerApi.stepExperimentV2).not.toHaveBeenCalled();

        act(() => getStreamHandler()({ type: 'status', protocolVersion: 2, runId: 1, status: 'paused' }));
        await act(async () => stepPromise);
        expect(bridge.workerApi.stepExperimentV2).toHaveBeenCalledWith(1, 'current');
        expect(useTrainingStore.getState().pauseReason).toBe('manual');
    });

    it('records automatic worker pause reasons and stops the local render loop', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));

        act(() => {
            result.current.play();
        });
        bridge.stopRenderLoop.mockClear();

        act(() => {
            getStreamHandler()({
                type: 'status',
                protocolVersion: 2,
                runId: 1,
                status: 'paused',
                pauseReason: 'diverged',
            });
        });

        expect(useTrainingStore.getState().status).toBe('paused');
        expect(useTrainingStore.getState().pauseReason).toBe('diverged');
        expect(bridge.stopRenderLoop).toHaveBeenCalledTimes(1);
    });

    it('preserves the final streamed snapshot before applying automatic paused status', async () => {
        renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const handler = getStreamHandler();

        act(() => {
            handler(makeEvidence(1, 2, 9, 'cadence'));
            handler({
                type: 'snapshot',
                protocolVersion: 2,
                runId: 1,
                snapshotId: 2,
                recipeFingerprint: INITIAL_PREPARED.identities.recipeFingerprint,
                model: { generationId: 1, revision: 9, step: 9, epoch: 0 },
                scalars: {
                    step: 9,
                    epoch: 0,
                    gridSize: 2,
                },
                checkpointTimeline: {
                    checkpoints: [
                        {
                            id: 9,
                            step: 9,
                            epoch: 0,
                            trainDataLoss: 0.2,
                            testDataLoss: 0.3,
                            label: 'Step 9',
                        },
                    ],
                    maxCheckpoints: 8,
                    evictedCount: 0,
                    liveCheckpointId: 9,
                    restoredCheckpointId: null,
                },
            });
            handler({
                type: 'status',
                protocolVersion: 2,
                runId: 1,
                status: 'paused',
                pauseReason: 'diverged',
            });
        });

        expect(currentEvidenceStep()).toBe(9);
        expect(useTrainingStore.getState().pauseReason).toBe('diverged');
        expect(useTrainingStore.getState().checkpointTimeline.checkpoints).toEqual([
            expect.objectContaining({ id: 9, step: 9 }),
        ]);
    });

    it('keeps strict streamed frames separate from worker-authored scientific evidence', async () => {
        renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const beforeEvaluation = useTrainingStore.getState().latestEvaluation;
        const beforeLiveSignal = useTrainingStore.getState().latestLiveSignal;

        act(() => getStreamHandler()({
            type: 'snapshot',
            protocolVersion: 2,
            runId: 1,
            snapshotId: 2,
            recipeFingerprint: INITIAL_PREPARED.identities.recipeFingerprint,
            model: { generationId: 1, revision: 1, step: 1, epoch: 0 },
            scalars: {
                step: 1,
                epoch: 0,
                gridSize: GRID_SIZE,
            },
            checkpointTimeline: {
                checkpoints: [],
                maxCheckpoints: 8,
                evictedCount: 0,
                liveCheckpointId: null,
                restoredCheckpointId: null,
            },
        }));

        expect(useTrainingStore.getState().latestEvaluation).toBe(beforeEvaluation);
        expect(useTrainingStore.getState().latestLiveSignal).toBe(beforeLiveSignal);
        expect(currentEvidenceStep()).toBe(0);
        expect(useTrainingStore.getState().checkpointTimeline.checkpoints).toEqual([]);
    });

    it.each(['missing', 'malformed'] as const)(
        'rejects strict streamed snapshots with %s checkpoint metadata before store mutation',
        async (kind) => {
            renderHook(() => useTraining());
            await waitFor(() => expect(currentEvidenceStep()).toBe(0));
            const before = useTrainingStore.getState();
            const valid = {
                type: 'snapshot',
                protocolVersion: 2,
                runId: 1,
                snapshotId: 2,
                model: { generationId: 1, revision: 1, step: 1, epoch: 0 },
                scalars: {
                    step: 1,
                    epoch: 0,
                    gridSize: GRID_SIZE,
                },
                checkpointTimeline: {
                    checkpoints: [],
                    maxCheckpoints: 8,
                    evictedCount: 0,
                    liveCheckpointId: null,
                    restoredCheckpointId: null,
                },
            } as const;
            const message = kind === 'missing'
                ? (({ checkpointTimeline: _timeline, ...rest }) => rest)(valid)
                : {
                    ...valid,
                    checkpointTimeline: {
                        ...valid.checkpointTimeline,
                        maxCheckpoints: 7,
                    },
                };

            act(() => getStreamHandler()(message as WorkerToMainMessage));

            const after = useTrainingStore.getState();
            expect(after.latestLiveSignal).toBe(before.latestLiveSignal);
            expect(after.latestEvaluation).toBe(before.latestEvaluation);
            expect(after.checkpointTimeline).toBe(before.checkpointTimeline);
            expect(after.frameVersion).toBe(before.frameVersion);
            expect(after.outputGridVersion).toBe(before.outputGridVersion);
            expect(after.paramsVersion).toBe(before.paramsVersion);
            expect(after.workerError).toMatch(/checkpoint|metadata/i);
        },
    );

    const resize = async (widths: number[]) => act(async () => {
        useTrainingStore.getState().beginConfigChange('network');
        expect((await usePlaygroundStore.getState().editRecipe((recipe) => setHiddenLayers(recipe, widths))).ok).toBe(true);
    });

    it('goes on training after direct network edits, once, with the last one', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const handler = getStreamHandler();
        act(() => result.current.play());
        bridge.postStreamCommand.mockClear();
        await resize([5]);
        await resize([6]);
        act(() => handler({ type: 'status', protocolVersion: 2, runId: 1, status: 'paused' }));

        await waitFor(() => expect(useTrainingStore.getState().status).toBe('running'));
        expect(useTrainingStore.getState().trainedRecipe?.model.hiddenLayers).toEqual([6]);
        expect(useTrainingStore.getState().pendingConfigSource).toBeNull();
        expect(bridge.postStreamCommand.mock.calls.map(([command]) => (command as { type: string }).type))
            .toEqual(['stopTraining', 'startTraining']);
    });

    it('goes on training when the last edit begins while the one before it finishes', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const handler = getStreamHandler();
        act(() => result.current.play());
        await resize([5]);
        act(() => useTrainingStore.getState().beginConfigChange('network'));
        act(() => handler({ type: 'status', protocolVersion: 2, runId: 1, status: 'paused' }));
        await waitFor(() => expect(useTrainingStore.getState().status).toBe('running'));
        expect(useTrainingStore.getState().pendingConfigSource).toBe('network');

        await act(async () => { await usePlaygroundStore.getState().editRecipe((recipe) => setHiddenLayers(recipe, [6])); });
        act(() => handler({ type: 'status', protocolVersion: 2, runId: 2, status: 'paused' }));
        await waitFor(() => expect(useTrainingStore.getState().trainedRecipe?.model.hiddenLayers).toEqual([6]));
        await waitFor(() => expect(useTrainingStore.getState().status).toBe('running'));
        expect(useTrainingStore.getState().pendingConfigSource).toBeNull();
    });

    it('does not start training after a direct edit while paused, or when pause is pressed during one', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const handler = getStreamHandler();
        await resize([5]);
        await waitFor(() => expect(useTrainingStore.getState().trainedRecipe?.model.hiddenLayers).toEqual([5]));
        await waitFor(() => expect(useTrainingStore.getState().runtimeSyncPending).toBe(false));
        expect(useTrainingStore.getState().status).toBe('idle');

        act(() => result.current.play());
        await resize([6]);
        act(() => result.current.pause());
        act(() => handler({ type: 'status', protocolVersion: 2, runId: 2, status: 'paused' }));
        await waitFor(() => expect(useTrainingStore.getState().trainedRecipe?.model.hiddenLayers).toEqual([6]));
        await waitFor(() => expect(useTrainingStore.getState().runtimeSyncPending).toBe(false));
        expect(useTrainingStore.getState().status).toBe('idle');
    });

    it('does not mark config-sync internal stops as manual pauses', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const handler = getStreamHandler();

        act(() => {
            result.current.play();
        });
        bridge.postStreamCommand.mockClear();
        await act(async () => {
            useTrainingStore.getState().beginConfigChange('data');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setSampleCount(recipe, DEFAULT_DATA.numSamples + 1),
            );
            expect(edited.ok).toBe(true);
        });
        act(() => handler({ type: 'status', protocolVersion: 2, runId: 1, status: 'paused' }));

        await waitFor(() => expect(bridge.workerApi.initializeExperimentV2).toHaveBeenCalledTimes(2));
        expect(bridge.postStreamCommand).toHaveBeenCalledTimes(1);
        expect(bridge.postStreamCommand).toHaveBeenCalledWith({ type: 'stopTraining', protocolVersion: 2 });
        expect(useTrainingStore.getState().pauseReason).toBeNull();
    });

    it('reports a worker error when a manual step fails', async () => {
        bridge.workerApi.stepExperimentV2.mockRejectedValueOnce(new Error('step exploded'));
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));

        await act(async () => {
            await result.current.step();
        });

        expect(useTrainingStore.getState().workerError).toBe('step exploded');
        expect(useTrainingStore.getState().status).toBe('paused');
        expect(useTrainingStore.getState().pauseReason).toBe('error');
    });

    it('restores strict checkpoint evidence atomically without changing generation', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        act(() => {
            useTrainingStore.getState().applyEvidence(makeEvidence(1, 2, 1, 'manual-step'));
        });
        expect(useTrainingStore.getState().latestLiveSignal).not.toBeNull();

        await act(async () => {
            await result.current.restoreCheckpoint(1);
        });

        expect(bridge.workerApi.restoreCheckpointV2).toHaveBeenCalledWith({
            type: 'restore-checkpoint',
            protocolVersion: 2,
            requestId: expect.any(Number),
            checkpointId: 1,
        });
        expect(bridge.discardPendingSnapshot).toHaveBeenCalledWith(1, 2);
        expect(bridge.newRunTo).toHaveBeenCalledTimes(1);
        expect(useTrainingStore.getState().evidenceGenerationId).toBe(1);
        expect(useTrainingStore.getState().latestLiveSignal).toBeNull();
        expect(useTrainingStore.getState().latestEvaluation).toMatchObject({
            trigger: 'restore',
            model: { generationId: 1, revision: 2, step: 0 },
        });
        expect(useTrainingStore.getState().checkpointTimeline.restoredCheckpointId).toBe(1);
        expect(currentEvidenceStep()).toBe(0);
        expect(useTrainingStore.getState().status).toBe('paused');
        expect(useTrainingStore.getState().pauseReason).toBe('manual');
    });

    it('applies a branch and its step budget in the current generation', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        act(() => useTrainingStore.getState().applyEvidence(makeEvidence(1, 2, 1, 'manual-step')));
        const resultFixture = makeV2Result(1, 0, 3, 'restore', makeSnapshot(0), INITIAL_PREPARED, 2);
        const source = {
            ...resultFixture.checkpointTimeline.checkpoints[0],
            trajectoryGuarantee: 'same-recipe-training-trajectory' as const,
        };
        const branched = {
            ...resultFixture,
            checkpointTimeline: {
                ...resultFixture.checkpointTimeline,
                checkpoints: [source, { ...source, id: 2, step: 1, label: 'Step 1' }],
                liveCheckpointId: 2,
                restoredCheckpointId: null,
                branch: { sourceCheckpointId: 1, previousCheckpointId: 2, targetStep: 7 },
            },
        };
        bridge.workerApi.branchCheckpointV2.mockResolvedValueOnce(branched);

        await act(async () => result.current.branchCheckpoint(1, 7));

        expect(bridge.workerApi.branchCheckpointV2).toHaveBeenCalledWith({
            type: 'branch-checkpoint', protocolVersion: 2, requestId: expect.any(Number),
            checkpointId: 1, trainingSteps: 7,
        });
        expect(bridge.workerApi.restoreCheckpointV2).not.toHaveBeenCalled();
        expect(bridge.newRunTo).toHaveBeenCalledTimes(1);
        expect(useTrainingStore.getState().checkpointTimeline).toEqual(branched.checkpointTimeline);
        expect(useTrainingStore.getState().status).toBe('paused');
        expect(currentEvidenceStep()).toBe(0);
    });

    it('rejects forged restore metadata before changing evidence, frame, or timeline', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const before = useTrainingStore.getState();
        const beforeFrame = getFrameVersions();
        const forged = makeV2Result(
            1,
            0,
            2,
            'restore',
            makeSnapshot(0),
            INITIAL_PREPARED,
            1,
        );
        forged.checkpointTimeline = {
            ...forged.checkpointTimeline,
            restoredCheckpointId: 99,
        };
        bridge.workerApi.restoreCheckpointV2.mockResolvedValueOnce(forged);
        bridge.discardPendingSnapshot.mockClear();

        await act(async () => result.current.restoreCheckpoint(1));

        const after = useTrainingStore.getState();
        expect(after.latestEvaluation).toBe(before.latestEvaluation);
        expect(after.latestLiveSignal).toBe(before.latestLiveSignal);
        expect(after.checkpointTimeline).toBe(before.checkpointTimeline);
        expect(getFrameVersions()).toEqual(beforeFrame);
        expect(bridge.discardPendingSnapshot).not.toHaveBeenCalled();
        expect(after.workerError).toMatch(/restoredCheckpointId|present|timeline/i);
    });

    it('does not publish a restore completion after the hook unmounts', async () => {
        const pending = deferred<ReturnType<typeof makeV2Result>>();
        bridge.workerApi.restoreCheckpointV2.mockReset().mockReturnValueOnce(pending.promise);
        const { result, unmount } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        bridge.discardPendingSnapshot.mockClear();
        let restorePromise!: Promise<void>;

        act(() => {
            restorePromise = result.current.restoreCheckpoint(1);
        });
        await waitFor(() => expect(bridge.workerApi.restoreCheckpointV2).toHaveBeenCalledTimes(1));
        unmount();
        const afterUnmount = useTrainingStore.getState();
        await act(async () => {
            pending.resolve(makeV2Result(
                1,
                0,
                2,
                'restore',
                makeSnapshot(0),
                INITIAL_PREPARED,
                1,
            ));
            await restorePromise;
        });

        const after = useTrainingStore.getState();
        expect(after.latestLiveSignal).toBe(afterUnmount.latestLiveSignal);
        expect(after.latestEvaluation).toBe(afterUnmount.latestEvaluation);
        expect(after.checkpointTimeline).toBe(afterUnmount.checkpointTimeline);
        expect(bridge.discardPendingSnapshot).not.toHaveBeenCalled();
    });

    it('clears pause reason on reset', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        useTrainingStore.getState().setPauseReason('diverged');

        await act(async () => {
            await result.current.reset();
        });

        expect(useTrainingStore.getState().status).toBe('idle');
        expect(useTrainingStore.getState().pauseReason).toBeNull();
    });

    it('replaces prior evidence with the reset generation initial evaluation', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const previousGeneration = useTrainingStore.getState().evidenceGenerationId;

        await act(async () => {
            await result.current.reset();
        });

        expect(currentEvidenceStep()).toBe(0);
        expect(useTrainingStore.getState().evidenceGenerationId).toBe((previousGeneration ?? 0) + 1);
        expect(useTrainingStore.getState().latestLiveSignal).toBeNull();
        expect(useTrainingStore.getState().latestEvaluation).toMatchObject({
            evaluationId: 1,
            trigger: 'initial',
            model: { revision: 0, step: 0, epoch: 0 },
        });
    });

    it('syncs config changes successfully and clears config loading state', async () => {
        const { unmount } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        bridge.workerApi.initializeExperimentV2.mockClear();

        await act(async () => {
            useTrainingStore.getState().beginConfigChange('data');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setSampleCount(recipe, DEFAULT_DATA.numSamples + 1),
            );
            expect(edited.ok).toBe(true);
        });

        await waitFor(() => expect(bridge.workerApi.initializeExperimentV2).toHaveBeenCalledTimes(1));
        await waitFor(() => expect(useTrainingStore.getState().evidenceGenerationId).toBe(2));
        expect(currentEvidenceStep()).toBe(0);

        expect(bridge.newRunTo).toHaveBeenCalledWith(2);
        expect(useTrainingStore.getState().pendingConfigSource).toBeNull();
        expect(useTrainingStore.getState().dataConfigLoading).toBe(false);
        expect(useTrainingStore.getState().configError).toBeNull();
        expect(useTrainingStore.getState().trainedRecipe?.data.sampleCount).toBe(DEFAULT_DATA.numSamples + 1);
        expect(useTrainingStore.getState().trainedRecipeSource).toBe('config-sync');

        unmount();
    });

    it('keeps Step available when updating the setup link fails after a config commit', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(useTrainingStore.getState().datasetStatus).toBe('ready'));
        const replaceState = vi.spyOn(window.history, 'replaceState').mockImplementationOnce(() => {
            throw new DOMException('History updates unavailable', 'SecurityError');
        });
        const targetCount = DEFAULT_DATA.numSamples + 1;

        await act(async () => {
            useTrainingStore.getState().beginConfigChange('data');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setSampleCount(recipe, targetCount),
            );
            expect(edited.ok).toBe(true);
        });

        await waitFor(() => expect(useTrainingStore.getState().pendingConfigSource).toBeNull());
        expect(replaceState).toHaveBeenCalledTimes(1);
        replaceState.mockRestore();
        expect(useTrainingStore.getState()).toMatchObject({
            evidenceGenerationId: 2, workerError: null, configError: null, datasetStatus: 'ready',
        });
        expect(usePlaygroundStore.getState().urlSyncNotice).toMatch(/setup link could not be updated/i);
        const access = usePlaygroundStore.getState().access;
        if (access.status !== 'ready') throw new Error('expected ready access');
        bridge.workerApi.stepExperimentV2.mockResolvedValueOnce(makeV2Result(
            2, 4, 2, 'manual-step', makeSnapshot(4, access.prepared.compiled.network), access.prepared,
        ));
        await act(() => result.current.step());
        expect(currentEvidenceStep()).toBe(4);
        expect(bridge.workerApi.initializeExperimentV2).toHaveBeenCalledTimes(2);
        expect(usePlaygroundStore.getState().syncToUrl().ok).toBe(true);
        expect(usePlaygroundStore.getState().urlSyncNotice).toBeNull();
    });

    it('records config sync failures and keeps the previous config snapshot retryable', async () => {
        const { unmount } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        bridge.workerApi.initializeExperimentV2.mockRejectedValueOnce(new Error('bad network'));

        await act(async () => {
            useTrainingStore.getState().beginConfigChange('network');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setHiddenLayers(recipe, [5, 3]),
            );
            expect(edited.ok).toBe(true);
        });

        await waitFor(() => expect(useTrainingStore.getState().configError).toBe('bad network'));

        expect(useTrainingStore.getState().configErrorSource).toBe('network');
        expect(useTrainingStore.getState().networkConfigLoading).toBe(false);
        expect(useTrainingStore.getState().pendingConfigSource).toBeNull();
        expect(useTrainingStore.getState().trainedRecipe?.model.hiddenLayers).toEqual(DEFAULT_NETWORK.hiddenLayers);
        expect(useTrainingStore.getState().trainedRecipeSource).toBe('initialize');

        bridge.workerApi.initializeExperimentV2.mockImplementationOnce(
            (request: WorkerExperimentRequestV2) => makeV2ResultForRequest(2, request),
        );
        act(() => {
            useTrainingStore.getState().retryConfigSync();
        });

        await waitFor(() => expect(useTrainingStore.getState().evidenceGenerationId).toBe(2));
        expect(currentEvidenceStep()).toBe(0);
        expect(useTrainingStore.getState().configError).toBeNull();
        expect(bridge.newRunTo).toHaveBeenCalledWith(2);
        expect(useTrainingStore.getState().trainedRecipe?.model.hiddenLayers).toEqual([5, 3]);
        expect(useTrainingStore.getState().trainedRecipeSource).toBe('config-sync');

        unmount();
    });

    it.each(['saved-run', 'url'] as const)('keeps the acknowledged model and retries the exact rejected %s request', async (source) => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(useTrainingStore.getState().datasetStatus).toBe('ready'));
        const candidate = {
            ...INITIAL_PREPARED.document,
            recipe: {
                ...INITIAL_PREPARED.document.recipe,
                model: { ...INITIAL_PREPARED.document.recipe.model, hiddenLayers: [3, 7] },
            },
        };
        const api = bridge.workerApi;
        api.initializeExperimentV2.mockRejectedValueOnce(new Error('recipe rejected'))
            .mockRejectedValueOnce(new Error('retry rejected'));
        await act(async () => {
            const playground = usePlaygroundStore.getState();
            if (source === 'url') {
                window.history.replaceState(null, '', encodeExperimentUrl(candidate));
                await playground.loadFromUrl();
            } else {
                await playground.replaceDocument(candidate, source);
            }
        });
        await waitFor(() => expect(useTrainingStore.getState().configError).toBe('recipe rejected'));
        expect(useTrainingStore.getState().configErrorSource).toBe(source);
        const rejected = api.initializeExperimentV2.mock.lastCall![0] as WorkerExperimentRequestV2;
        expect(rejected.document.recipe).toEqual(candidate.recipe);
        act(() => useTrainingStore.getState().retryConfigSync());
        await waitFor(() => expect(useTrainingStore.getState().configError).toBe('retry rejected'));
        expect(useTrainingStore.getState().configErrorSource).toBe(source);
        expect(api.initializeExperimentV2.mock.lastCall![0].document).toEqual(rejected.document);
        expect(usePlaygroundStore.getState().access).toMatchObject({ prepared: { identities: INITIAL_PREPARED.identities } });

        // Replies come from the worker's independently accepted recipe.
        const restored = makeV2Result(1, 0, 2, 'restore', makeSnapshot(0), INITIAL_PREPARED, 1);
        api.restoreCheckpointV2.mockResolvedValueOnce(restored);
        await act(() => result.current.restoreCheckpoint(1));
        expect(useTrainingStore.getState().latestEvaluation?.model).toEqual(restored.evidence.latestEvaluation!.model);
        const reset = makeV2Result(2, 0, 1, 'initial', makeSnapshot(0), INITIAL_PREPARED);
        api.resetExperimentV2.mockResolvedValueOnce(reset);
        await act(() => result.current.reset());
        expect(useTrainingStore.getState().latestEvaluation?.model).toEqual(reset.evidence.latestEvaluation!.model);
        expect(useTrainingStore.getState().workerError).toBeNull();
        expect(window.location.hash).toBe(encodeExperimentUrl(INITIAL_PREPARED.document));

        act(() => useTrainingStore.getState().retryConfigSync());
        await waitFor(() => expect(useTrainingStore.getState().evidenceGenerationId).toBe(3));
        expect(useTrainingStore.getState().trainedRecipe).toEqual(candidate.recipe);
        expect(window.location.hash).toBe(encodeExperimentUrl(candidate));
    });

    it('recovers the superseded worker commit when a later request rejects before its reply arrives', async () => {
        renderHook(() => useTraining());
        await waitFor(() => expect(useTrainingStore.getState().datasetStatus).toBe('ready'));
        const api = bridge.workerApi.initializeExperimentV2;
        const committed = deferred<ReturnType<typeof makeV2Result>>();
        const rejected = deferred<ReturnType<typeof makeV2Result>>();
        api.mockClear().mockImplementationOnce(() => committed.promise).mockImplementationOnce(() => rejected.promise);
        await act(() => usePlaygroundStore.getState().editRecipe((recipe) => setHiddenLayers(recipe, [3])).then(() => {}));
        await waitFor(() => expect(api).toHaveBeenCalledTimes(1));
        const first = api.mock.calls[0][0] as WorkerExperimentRequestV2;
        await act(() => usePlaygroundStore.getState().editRecipe((recipe) => setHiddenLayers(recipe, [7])).then(() => {}));
        await waitFor(() => expect(api).toHaveBeenCalledTimes(2));
        await act(async () => {
            rejected.reject(new Error('second recipe rejected'));
            committed.resolve(await makeV2ResultForRequest(2, first));
        });
        await waitFor(() => expect(useTrainingStore.getState()).toMatchObject({
            configError: 'second recipe rejected', evidenceGenerationId: 2, datasetStatus: 'ready', runtimeSyncPending: false,
        }));
        expect(useTrainingStore.getState().trainedRecipe).toEqual(first.document.recipe);
        expect(usePlaygroundStore.getState().access).toMatchObject({ prepared: { document: first.document } });
        expect(decodeExperimentUrl(window.location.hash)).toEqual({ ok: true, value: first.document });
    });

    it('forwards WebGPU grid toggles to the worker after initialization', async () => {
        renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        bridge.workerApi.setWebGpuEnabled.mockClear();

        act(() => {
            usePlaygroundStore.setState((state) => ({
                featuresUI: { ...state.featuresUI, webgpuGrid: false },
            }));
        });

        await waitFor(() => expect(bridge.workerApi.setWebGpuEnabled).toHaveBeenCalledWith(false));
    });

    it('drops stale config sync completions after a newer config wins', async () => {
        renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));

        const first = deferred<ReturnType<typeof makeV2Result>>();
        const second = deferred<ReturnType<typeof makeV2Result>>();
        bridge.workerApi.initializeExperimentV2
            .mockReset()
            .mockImplementationOnce(() => first.promise)
            .mockImplementationOnce(() => second.promise);
        bridge.newRunTo.mockClear();

        await act(async () => {
            useTrainingStore.getState().beginConfigChange('data');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setSampleCount(recipe, DEFAULT_DATA.numSamples + 1),
            );
            expect(edited.ok).toBe(true);
        });
        await waitFor(() => expect(bridge.workerApi.initializeExperimentV2).toHaveBeenCalledTimes(1));

        await act(async () => {
            useTrainingStore.getState().beginConfigChange('data');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setSampleCount(recipe, DEFAULT_DATA.numSamples + 2),
            );
            expect(edited.ok).toBe(true);
        });
        await waitFor(() => expect(bridge.workerApi.initializeExperimentV2).toHaveBeenCalledTimes(2));

        await act(async () => {
            const request = bridge.workerApi.initializeExperimentV2.mock.calls[1]![0] as unknown as WorkerExperimentRequestV2;
            second.resolve(await makeV2ResultForRequest(2, request));
            await second.promise;
        });
        await waitFor(() => expect(useTrainingStore.getState().evidenceGenerationId).toBe(2));

        await act(async () => {
            const request = bridge.workerApi.initializeExperimentV2.mock.calls[0]![0] as unknown as WorkerExperimentRequestV2;
            first.resolve(await makeV2ResultForRequest(2, request));
            await first.promise;
        });

        expect(currentEvidenceStep()).toBe(0);
        expect(useTrainingStore.getState().pendingConfigSource).toBeNull();
        expect(useTrainingStore.getState().configError).toBeNull();
        expect(bridge.newRunTo).toHaveBeenCalledWith(2);
        expect(bridge.newRunTo).toHaveBeenCalledTimes(1);
    });

    it('awaits one acknowledged pause before the newest overlapping config mutation', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const handler = getStreamHandler();
        act(() => result.current.play());
        bridge.postStreamCommand.mockClear();
        bridge.workerApi.initializeExperimentV2.mockClear();

        await act(async () => {
            useTrainingStore.getState().beginConfigChange('data');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setSampleCount(recipe, DEFAULT_DATA.numSamples + 1),
            );
            expect(edited.ok).toBe(true);
        });
        await act(async () => {
            useTrainingStore.getState().beginConfigChange('data');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setSampleCount(recipe, DEFAULT_DATA.numSamples + 2),
            );
            expect(edited.ok).toBe(true);
        });

        expect(bridge.postStreamCommand).toHaveBeenCalledTimes(1);
        expect(bridge.postStreamCommand).toHaveBeenCalledWith({ type: 'stopTraining', protocolVersion: 2 });
        expect(bridge.workerApi.initializeExperimentV2).not.toHaveBeenCalled();

        act(() => handler({ type: 'status', protocolVersion: 2, runId: 1, status: 'paused' }));
        await waitFor(() => expect(bridge.workerApi.initializeExperimentV2).toHaveBeenCalledTimes(1));
        const request = bridge.workerApi.initializeExperimentV2.mock.calls[0]![0] as WorkerExperimentRequestV2;
        expect(request.requestId).toBe(3);
        expect(request.document.recipe.data.sampleCount).toBe(DEFAULT_DATA.numSamples + 2);
        await waitFor(() => expect(useTrainingStore.getState().pendingConfigSource).toBeNull());
        expect(useTrainingStore.getState().trainedRecipe?.data.sampleCount)
            .toBe(DEFAULT_DATA.numSamples + 2);
    });

    it('keeps committed generation identity when auxiliary config hydration fails', async () => {
        renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        bridge.workerApi.initializeExperimentV2.mockImplementationOnce(
            (request: WorkerExperimentRequestV2) => makeV2ResultForRequest(2, request),
        );
        bridge.workerApi.getDatasetPointsV2.mockRejectedValueOnce(new Error('points hydration failed'));

        await act(async () => {
            useTrainingStore.getState().beginConfigChange('data');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setSampleCount(recipe, DEFAULT_DATA.numSamples + 1),
            );
            expect(edited.ok).toBe(true);
        });
        const currentAccess = usePlaygroundStore.getState().access;
        if (currentAccess.status !== 'ready') throw new Error('expected ready access');
        const expectedFingerprint = currentAccess.prepared.identities.recipeFingerprint;

        await waitFor(() => expect(useTrainingStore.getState().evidenceGenerationId).toBe(2));
        expect(currentEvidenceStep()).toBe(0);
        await waitFor(() => expect(useTrainingStore.getState().workerError).toBe('points hydration failed'));
        expect(useTrainingStore.getState().evidenceGenerationId).toBe(2);
        expect(useTrainingStore.getState().trainedRecipeFingerprint).toBe(expectedFingerprint);
        expect(useTrainingStore.getState().trainedRecipe?.data.sampleCount)
            .toBe(DEFAULT_DATA.numSamples + 1);
        expect(useTrainingStore.getState().configError).toBeNull();
        expect(useTrainingStore.getState().pendingConfigSource).toBeNull();
        expect(useTrainingStore.getState().status).toBe('paused');
        expect(useTrainingStore.getState().datasetStatus).toBe('error');
        expect(useTrainingStore.getState().datasetError).toBe('points hydration failed');
    });

    it('rejects a foreign split response without publishing either split', async () => {
        bridge.workerApi.getDatasetPointsV2.mockImplementationOnce((runId: number) => ({
            ...makeDatasetPoints(runId),
            runId: runId + 1,
        }));
        renderHook(() => useTraining());
        await waitFor(() => expect(useTrainingStore.getState().datasetStatus).toBe('error'));
        expect(useTrainingStore.getState()).toMatchObject({
            evidenceGenerationId: 1,
            datasetError: 'dataset points do not match the active experiment',
            trainPoints: [],
            testPoints: [],
        });
    });

    it('drops a manual-step completion after a prepared generation wins', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const staleStep = deferred<ReturnType<typeof makeV2Result>>();
        bridge.workerApi.stepExperimentV2.mockReset().mockReturnValueOnce(staleStep.promise);
        bridge.workerApi.initializeExperimentV2.mockImplementationOnce(
            (request: WorkerExperimentRequestV2) => makeV2ResultForRequest(2, request),
        );

        let stepPromise!: Promise<void>;
        act(() => {
            stepPromise = result.current.step();
        });
        await waitFor(() => expect(bridge.workerApi.stepExperimentV2).toHaveBeenCalledTimes(1));
        await act(async () => {
            useTrainingStore.getState().beginConfigChange('data');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setSampleCount(recipe, DEFAULT_DATA.numSamples + 1),
            );
            expect(edited.ok).toBe(true);
        });
        await waitFor(() => expect(useTrainingStore.getState().evidenceGenerationId).toBe(2));

        await act(async () => {
            staleStep.resolve(makeV2Result(1, 4, 2));
            await stepPromise;
        });
        expect(currentEvidenceStep()).toBe(0);
        expect(useTrainingStore.getState().evidenceGenerationId).toBe(2);
        expect(useTrainingStore.getState().workerError).toBeNull();
    });

    it('blocks play during a manual step and drops a result older than streamed revision', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const pendingStep = deferred<ReturnType<typeof makeV2Result>>();
        bridge.workerApi.stepExperimentV2.mockReset().mockReturnValueOnce(pendingStep.promise);
        bridge.postStreamCommand.mockClear();

        let stepPromise!: Promise<void>;
        act(() => {
            stepPromise = result.current.step();
        });
        await waitFor(() => expect(bridge.workerApi.stepExperimentV2).toHaveBeenCalledTimes(1));
        act(() => result.current.play());
        expect(bridge.postStreamCommand).not.toHaveBeenCalledWith(
            expect.objectContaining({ type: 'startTraining', protocolVersion: 2 }),
        );

        act(() => {
            getStreamHandler()(makeEvidence(1, 2, 5, 'cadence'));
            getStreamHandler()({
                type: 'snapshot',
                protocolVersion: 2,
                runId: 1,
                snapshotId: 5,
                recipeFingerprint: INITIAL_PREPARED.identities.recipeFingerprint,
                model: { generationId: 1, revision: 5, step: 5, epoch: 0 },
                scalars: {
                    step: 5,
                    epoch: 0,
                    gridSize: 2,
                },
                checkpointTimeline: {
                    checkpoints: [],
                    maxCheckpoints: 8,
                    evictedCount: 0,
                    liveCheckpointId: null,
                    restoredCheckpointId: null,
                },
            });
        });
        expect(currentEvidenceStep()).toBe(5);

        await act(async () => {
            pendingStep.resolve(makeV2Result(1, 4, 3));
            await stepPromise;
        });
        expect(currentEvidenceStep()).toBe(5);
        expect(useTrainingStore.getState().latestLiveSignal?.model.revision).toBe(5);

        bridge.postStreamCommand.mockClear();
        act(() => result.current.play());
        expect(bridge.postStreamCommand).toHaveBeenCalledWith(
            expect.objectContaining({ type: 'startTraining', protocolVersion: 2 }),
        );
    });

    it('drops a direct-step result older than a newer forced evaluation despite a stale live signal', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const handler = getStreamHandler();
        const staleLive = makeEvidence(1, 2, 2_450, 'cadence', INITIAL_PREPARED, 2_450);
        const currentPause = makeEvidence(1, 3, 2_500, 'pause', INITIAL_PREPARED, 2_500);
        act(() => {
            handler(staleLive);
            handler({
                type: 'evidence',
                protocolVersion: 2,
                latestEvaluation: currentPause.latestEvaluation,
            });
        });
        bridge.workerApi.stepExperimentV2.mockResolvedValueOnce(makeV2Result(
            1,
            2_490,
            4,
            'manual-step',
            makeSnapshot(2_490),
            INITIAL_PREPARED,
            2_490,
        ));

        await act(async () => result.current.step());

        expect(useTrainingStore.getState().workerError).toBeNull();
        expect(useTrainingStore.getState().latestLiveSignal?.model.revision).toBe(2_450);
        expect(useTrainingStore.getState().latestEvaluation?.model.revision).toBe(2_500);
    });

    it('restores the current high-speed checkpoint from the newer pause evaluation revision', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const handler = getStreamHandler();
        const streamed = makeEvidence(1, 2, 2_450, 'cadence', INITIAL_PREPARED, 2_450);
        const paused = makeEvidence(1, 3, 2_500, 'pause', INITIAL_PREPARED, 2_500);
        const checkpoint = {
            id: 501,
            step: 2_500,
            epoch: 250,
            trainDataLoss: 0.1,
            testDataLoss: 0.2,
            label: 'Step 2500',
        };
        act(() => {
            handler(streamed);
            handler({
                type: 'evidence',
                protocolVersion: 2,
                latestEvaluation: paused.latestEvaluation,
            });
            handler({
                type: 'status',
                protocolVersion: 2,
                runId: 1,
                status: 'paused',
                checkpointTimeline: {
                    checkpoints: [checkpoint],
                    maxCheckpoints: 8,
                    evictedCount: 493,
                    liveCheckpointId: checkpoint.id,
                    restoredCheckpointId: null,
                },
            });
        });
        expect(useTrainingStore.getState().latestLiveSignal?.model.revision).toBe(2_450);
        expect(useTrainingStore.getState().latestEvaluation?.model.revision).toBe(2_500);

        const restored = makeV2Result(
            1,
            2_500,
            4,
            'restore',
            makeSnapshot(2_500),
            INITIAL_PREPARED,
            2_501,
        );
        restored.checkpointTimeline = {
            checkpoints: [checkpoint],
            maxCheckpoints: 8,
            evictedCount: 493,
            liveCheckpointId: checkpoint.id,
            restoredCheckpointId: checkpoint.id,
        };
        bridge.workerApi.restoreCheckpointV2.mockResolvedValueOnce(restored);

        await act(async () => result.current.restoreCheckpoint(checkpoint.id));

        expect(useTrainingStore.getState().workerError).toBeNull();
        expect(useTrainingStore.getState().latestEvaluation?.model).toMatchObject({
            generationId: 1,
            revision: 2_501,
            step: 2_500,
        });
        expect(useTrainingStore.getState().checkpointTimeline.restoredCheckpointId)
            .toBe(checkpoint.id);
    });

    it('does not start training while a config sync is pending', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));

        const pending = deferred<ReturnType<typeof makeV2Result>>();
        bridge.workerApi.initializeExperimentV2.mockReset().mockReturnValueOnce(pending.promise);
        bridge.postStreamCommand.mockClear();
        bridge.startRenderLoop.mockClear();

        await act(async () => {
            useTrainingStore.getState().beginConfigChange('data');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setSampleCount(recipe, DEFAULT_DATA.numSamples + 1),
            );
            expect(edited.ok).toBe(true);
        });
        await waitFor(() => expect(bridge.workerApi.initializeExperimentV2).toHaveBeenCalledTimes(1));

        act(() => {
            result.current.play();
        });

        expect(useTrainingStore.getState().status).toBe('idle');
        expect(bridge.startRenderLoop).not.toHaveBeenCalled();
        expect(bridge.postStreamCommand).not.toHaveBeenCalledWith(expect.objectContaining({ type: 'startTraining', protocolVersion: 2 }));

        await act(async () => {
            const request = bridge.workerApi.initializeExperimentV2.mock.calls[0]![0] as unknown as WorkerExperimentRequestV2;
            pending.resolve(await makeV2ResultForRequest(2, request));
            await pending.promise;
        });
        await waitFor(() => expect(useTrainingStore.getState().evidenceGenerationId).toBe(2));
        expect(currentEvidenceStep()).toBe(0);
    });

    it('does not step or reset while config sync is pending', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        bridge.workerApi.stepExperimentV2.mockClear();
        bridge.workerApi.resetExperimentV2.mockClear();

        act(() => {
            useTrainingStore.setState({ pendingConfigSource: 'training', trainingConfigLoading: true });
        });

        await act(async () => {
            await result.current.step();
            await result.current.reset();
        });

        expect(bridge.workerApi.stepExperimentV2).not.toHaveBeenCalled();
        expect(bridge.workerApi.resetExperimentV2).not.toHaveBeenCalled();
        expect(useTrainingStore.getState().pendingConfigSource).toBe('training');
    });

    it('waits for pause acknowledgement and uses only strict V2 lifecycle methods', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));

        await act(async () => {
            await result.current.step();
        });
        act(() => result.current.play());
        bridge.postStreamCommand.mockClear();
        let resetPromise!: Promise<void>;
        act(() => {
            resetPromise = result.current.reset();
        });
        expect(bridge.postStreamCommand).toHaveBeenCalledWith({ type: 'stopTraining', protocolVersion: 2 });
        act(() => getStreamHandler()({ type: 'status', protocolVersion: 2, runId: 1, status: 'paused' }));
        await act(async () => resetPromise);
        await act(async () => result.current.restoreCheckpoint(1));

        expect(bridge.workerApi.stepExperimentV2).toHaveBeenCalledWith(1, 'current');
        expect(bridge.workerApi.resetExperimentV2).toHaveBeenCalledTimes(1);
        expect(bridge.workerApi.restoreCheckpointV2).toHaveBeenCalledTimes(1);
        expect(bridge.newRunTo).toHaveBeenCalledTimes(2);
        expect(useTrainingStore.getState().checkpointTimeline.restoredCheckpointId).toBe(1);
    });

    it('waits for worker pause acknowledgement before restoring a running checkpoint', async () => {
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        act(() => result.current.play());
        expect(useTrainingStore.getState().status).toBe('running');
        bridge.postStreamCommand.mockClear();

        let restorePromise!: Promise<void>;
        act(() => {
            restorePromise = result.current.restoreCheckpoint(1);
        });
        expect(bridge.postStreamCommand).toHaveBeenCalledWith({ type: 'stopTraining', protocolVersion: 2 });
        expect(bridge.workerApi.restoreCheckpointV2).not.toHaveBeenCalled();

        act(() => getStreamHandler()({ type: 'status', protocolVersion: 2, runId: 1, status: 'paused' }));
        await act(async () => restorePromise);
        expect(bridge.workerApi.restoreCheckpointV2).toHaveBeenCalledTimes(1);
    });

    it('applies streamed V2 evidence immediately and pauses only for current-generation errors', async () => {
        renderHook(() => useTraining());
        await waitFor(() => expect(useTrainingStore.getState().evidenceGenerationId).toBe(1));
        const handler = getStreamHandler();
        const initialEvaluationVersion = useTrainingStore.getState().evaluationHistoryVersion;

        act(() => {
            handler(makeEvidence(1, 2, 2, 'cadence'));
        });
        expect(useTrainingStore.getState().latestEvaluation?.evaluationId).toBe(2);
        expect(useTrainingStore.getState().evaluationHistoryVersion)
            .toBe(initialEvaluationVersion + 1);

        act(() => {
            handler({
                type: 'worker-error',
                protocolVersion: 2,
                requestId: 1,
                generationId: null,
                code: 'stale-request',
                path: '$.requestId',
                message: 'late preparation failure',
                source: 'preparation',
            });
            handler({
                type: 'worker-error',
                protocolVersion: 2,
                requestId: null,
                generationId: 999,
                code: 'runtime-failure',
                path: '$',
                message: 'stale run failed',
                source: 'runtime',
            });
        });
        expect(useTrainingStore.getState().workerError).toBeNull();
        expect(useTrainingStore.getState().status).toBe('idle');

        act(() => {
            handler({
                type: 'worker-error',
                protocolVersion: 2,
                requestId: null,
                generationId: 1,
                code: 'evaluation-failed',
                path: '$.evaluation',
                message: 'current evaluation failed',
                source: 'evaluation',
            });
        });
        expect(useTrainingStore.getState().workerError).toBe('current evaluation failed');
        expect(useTrainingStore.getState().status).toBe('paused');
        expect(useTrainingStore.getState().pauseReason).toBe('error');
    });

    it('isolates stale and current preparation errors from the last valid run', async () => {
        renderHook(() => useTraining());
        await waitFor(() => expect(currentEvidenceStep()).toBe(0));
        const handler = getStreamHandler();
        const pending = deferred<ReturnType<typeof makeV2Result>>();
        bridge.workerApi.initializeExperimentV2.mockReset().mockReturnValueOnce(pending.promise);

        await act(async () => {
            useTrainingStore.getState().beginConfigChange('data');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setSampleCount(recipe, DEFAULT_DATA.numSamples + 1),
            );
            expect(edited.ok).toBe(true);
        });
        await waitFor(() => expect(bridge.workerApi.initializeExperimentV2).toHaveBeenCalledTimes(1));
        const request = bridge.workerApi.initializeExperimentV2.mock.calls[0]![0] as WorkerExperimentRequestV2;

        act(() => {
            handler({
                type: 'worker-error',
                protocolVersion: 2,
                requestId: request.requestId - 1,
                generationId: null,
                code: 'stale-request',
                path: '$.requestId',
                message: 'stale preparation failed',
                source: 'preparation',
            });
        });
        expect(useTrainingStore.getState().configError).toBeNull();

        act(() => {
            handler({
                type: 'worker-error',
                protocolVersion: 2,
                requestId: request.requestId,
                generationId: null,
                code: 'invalid-experiment',
                path: '$.document',
                message: 'current preparation failed',
                source: 'preparation',
            });
        });
        expect(useTrainingStore.getState().configError).toBe('current preparation failed');
        expect(useTrainingStore.getState().workerError).toBeNull();
        expect(currentEvidenceStep()).toBe(0);
        expect(useTrainingStore.getState().evidenceGenerationId).toBe(1);

        await act(async () => {
            pending.resolve(makeV2Result(404, 40));
            await pending.promise;
        });
        expect(currentEvidenceStep()).toBe(0);
        expect(useTrainingStore.getState().evidenceGenerationId).toBe(1);
    });

    it('does not skip queued cadence evaluations when a direct step result jumps ahead', async () => {
        const direct = makeV2Result(1, 4, 3, 'manual-step');
        bridge.workerApi.stepExperimentV2.mockResolvedValueOnce(direct);
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(useTrainingStore.getState().latestEvaluation?.evaluationId).toBe(1));
        const handler = getStreamHandler();
        const initialEvaluationVersion = useTrainingStore.getState().evaluationHistoryVersion;

        await act(async () => {
            await result.current.step();
        });
        expect(useTrainingStore.getState().latestLiveSignal?.model.step).toBe(4);
        expect(useTrainingStore.getState().latestEvaluation?.evaluationId).toBe(1);
        expect(useTrainingStore.getState().evaluationHistoryVersion).toBe(initialEvaluationVersion);

        act(() => {
            handler(makeEvidence(1, 2, 4, 'cadence'));
            handler(direct.evidence);
        });
        expect(useTrainingStore.getState().latestEvaluation?.evaluationId).toBe(3);
        expect(useTrainingStore.getState().evaluationHistoryVersion)
            .toBe(initialEvaluationVersion + 2);

        act(() => handler(direct.evidence));
        expect(useTrainingStore.getState().evaluationHistoryVersion)
            .toBe(initialEvaluationVersion + 2);
    });

    it('ignores a superseded mount rejection after the newest prepared request wins', async () => {
        const first = deferred<ReturnType<typeof makeV2Result>>();
        bridge.workerApi.initializeExperimentV2
            .mockReset()
            .mockImplementationOnce(() => first.promise)
            .mockImplementationOnce((request: WorkerExperimentRequestV2) => (
                makeV2ResultForRequest(1, request)
            ));
        renderHook(() => useTraining());
        await waitFor(() => expect(bridge.workerApi.initializeExperimentV2).toHaveBeenCalledTimes(1));

        await act(async () => {
            useTrainingStore.getState().beginConfigChange('data');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setSampleCount(recipe, DEFAULT_DATA.numSamples + 1),
            );
            expect(edited.ok).toBe(true);
        });
        await waitFor(() => expect(useTrainingStore.getState().evidenceGenerationId).toBe(1));

        await act(async () => {
            first.reject(new Error('superseded mount failed'));
            await first.promise.catch(() => undefined);
        });
        expect(currentEvidenceStep()).toBe(0);
        expect(useTrainingStore.getState().evidenceGenerationId).toBe(1);
        expect(useTrainingStore.getState().workerError).toBeNull();
        const requests = bridge.workerApi.initializeExperimentV2.mock.calls
            .map((call) => (call[0] as WorkerExperimentRequestV2).requestId);
        expect(requests).toEqual([1, 2]);
    });

    it('keeps the stream channel live when prepared changes during mount hydration', async () => {
        const stalePoints = deferred<WorkerDatasetPointsV2>();
        bridge.workerApi.initializeExperimentV2
            .mockReset()
            .mockImplementationOnce((request: WorkerExperimentRequestV2) => (
                makeV2ResultForRequest(1, request)
            ))
            .mockImplementationOnce((request: WorkerExperimentRequestV2) => (
                makeV2ResultForRequest(2, request)
            ));
        bridge.workerApi.getDatasetPointsV2.mockReturnValueOnce(stalePoints.promise);
        const { result } = renderHook(() => useTraining());
        await waitFor(() => expect(bridge.workerApi.getDatasetPointsV2).toHaveBeenCalledTimes(1));
        expect(currentEvidenceStep()).toBe(0);
        expect(useTrainingStore.getState().datasetStatus).toBe('loading');
        const firstDataset = makeDatasetPoints(1);

        await act(async () => {
            useTrainingStore.getState().beginConfigChange('data');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setSampleCount(recipe, DEFAULT_DATA.numSamples + 1),
            );
            expect(edited.ok).toBe(true);
        });
        await waitFor(() => expect(useTrainingStore.getState().evidenceGenerationId).toBe(2));
        await waitFor(() => expect(useTrainingStore.getState().pendingConfigSource).toBeNull());

        expect(bridge.setupStreamChannel).toHaveBeenCalledTimes(1);
        expect(bridge.setupStreamChannel.mock.invocationCallOrder[0])
            .toBeLessThan(bridge.workerApi.initializeExperimentV2.mock.invocationCallOrder[0]!);
        bridge.postStreamCommand.mockClear();
        act(() => result.current.play());
        expect(bridge.postStreamCommand).toHaveBeenCalledWith({
            type: 'startTraining',
            protocolVersion: 2,
            stepsPerFrame: 5,
        });

        const currentAccess = usePlaygroundStore.getState().access;
        if (currentAccess.status !== 'ready') throw new Error('expected ready access');
        act(() => getStreamHandler()(makeEvidence(
            2,
            2,
            21,
            'cadence',
            currentAccess.prepared,
        )));
        expect(useTrainingStore.getState().latestEvaluation?.evaluationId).toBe(2);
        expect(useTrainingStore.getState().evidenceGenerationId).toBe(2);

        await act(async () => {
            stalePoints.resolve({
                ...firstDataset,
                trainPoints: firstDataset.trainPoints.map((point) => ({ ...point, x: 9 })),
            });
            await stalePoints.promise;
        });
        expect(useTrainingStore.getState().datasetStatus).toBe('ready');
        const currentDataset = makeDatasetPoints(2);
        expect(useTrainingStore.getState().trainPoints).toEqual(currentDataset.trainPoints);
        expect(useTrainingStore.getState().testPoints).toEqual(currentDataset.testPoints);
        expect(useTrainingStore.getState().workerError).toBeNull();
    });

    it('does not apply initialization completion after unmount', async () => {
        const pending = deferred<ReturnType<typeof makeV2Result>>();
        bridge.workerApi.initializeExperimentV2.mockReset().mockReturnValueOnce(pending.promise);
        const { unmount } = renderHook(() => useTraining());
        await waitFor(() => expect(bridge.workerApi.initializeExperimentV2).toHaveBeenCalledTimes(1));
        bridge.newRunTo.mockClear();

        unmount();
        await act(async () => {
            pending.resolve(makeV2Result(303, 30));
            await pending.promise;
        });

        expect(bridge.terminateWorker).toHaveBeenCalledTimes(1);
        expect(bridge.newRunTo).not.toHaveBeenCalled();
        expect(useTrainingStore.getState().latestLiveSignal).toBeNull();
        expect(useTrainingStore.getState().latestEvaluation).toBeNull();
    });

    it('clears a dead worker session and accepts a restarted lower generation', async () => {
        const first = renderHook(() => useTraining());
        await waitFor(() => expect(useTrainingStore.getState().evidenceGenerationId).toBe(1));
        const pendingConfig = deferred<ReturnType<typeof makeV2Result>>();
        bridge.workerApi.initializeExperimentV2.mockReset().mockReturnValueOnce(pendingConfig.promise);

        await act(async () => {
            useTrainingStore.getState().beginConfigChange('data');
            const edited = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setSampleCount(recipe, DEFAULT_DATA.numSamples + 1),
            );
            expect(edited.ok).toBe(true);
        });
        await waitFor(() => expect(bridge.workerApi.initializeExperimentV2).toHaveBeenCalledTimes(1));
        first.unmount();

        expect(useTrainingStore.getState().evidenceGenerationId).toBeNull();
        expect(useTrainingStore.getState().latestLiveSignal).toBeNull();
        expect(useTrainingStore.getState().latestEvaluation).toBeNull();
        expect(useTrainingStore.getState().pendingConfigSource).toBeNull();
        expect(useTrainingStore.getState().dataConfigLoading).toBe(false);
        await act(async () => {
            pendingConfig.resolve(makeV2Result(2, 20));
            await pendingConfig.promise;
        });
        expect(useTrainingStore.getState().latestEvaluation).toBeNull();

        bridge.workerApi.initializeExperimentV2.mockReset().mockImplementationOnce(
            (request: WorkerExperimentRequestV2) => makeV2ResultForRequest(1, request),
        );
        renderHook(() => useTraining());
        await waitFor(() => expect(useTrainingStore.getState().evidenceGenerationId).toBe(1));
        expect(currentEvidenceStep()).toBe(0);
        const restartedAccess = usePlaygroundStore.getState().access;
        if (restartedAccess.status !== 'ready') throw new Error('expected ready access');
        expect(useTrainingStore.getState().trainedRecipeFingerprint)
            .toBe(restartedAccess.prepared.identities.recipeFingerprint);
    });

});
