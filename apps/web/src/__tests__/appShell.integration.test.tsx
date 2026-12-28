import { beforeEach, describe, expect, it, vi } from 'vitest';
import { act, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'jest-axe';
import App from '../App.tsx';
import { LAB_SECTIONS } from '../productShell/atelierTypes.ts';
import { useLayoutStore } from '../store/useLayoutStore.ts';
import { usePlaygroundStore } from '../store/usePlaygroundStore.ts';
import { useTrainingStore } from '../store/useTrainingStore.ts';
import { useExperimentMemoryStore } from '../store/experimentMemoryStore.ts';
import {
    encodeExperimentUrl,
    prepareExperimentDocument,
    type LiveTrainingSignal,
    type PairedEvaluation,
    type PreparedExperimentDocumentV2,
} from '@nn-playground/shared';

const trainingMock = {
    play: vi.fn(),
    pause: vi.fn(),
    step: vi.fn(),
    reset: vi.fn(),
    restoreCheckpoint: vi.fn(),
};

const INITIAL_ACCESS = usePlaygroundStore.getState().access;
if (INITIAL_ACCESS.status !== 'ready') throw new Error('missing app-shell prepared fixture');
const INITIAL_PREPARED = INITIAL_ACCESS.prepared;

vi.mock('../hooks/useTraining.ts', () => ({
    useTraining: () => trainingMock,
}));

vi.mock('../components/controls/ConfigPanel.tsx', () => ({
    ConfigPanel: () => <div>Mock Config Panel</div>,
}));
vi.mock('../components/controls/InspectionPanel.tsx', () => ({
    InspectionPanel: () => <div>Mock Inspection</div>,
}));
vi.mock('../components/controls/CodeExportPanel.tsx', () => ({
    CodeExportPanel: () => <div>Mock Code Export</div>,
}));
vi.mock('../components/visualization/NetworkGraph.tsx', () => ({
    NetworkGraph: () => <div>Mock Topology Graph</div>,
}));
vi.mock('../components/visualization/DecisionBoundaryCanvas.tsx', () => ({
    DecisionBoundaryCanvas: () => <div data-decision-boundary-canvas>Mock Boundary</div>,
}));
vi.mock('../components/visualization/LossChart.tsx', () => ({
    LossChart: () => <div>Mock Loss Chart</div>,
}));
vi.mock('../components/visualization/ConfusionMatrix.tsx', () => ({
    ConfusionMatrix: () => <div>Mock Confusion Matrix</div>,
}));
vi.mock('../components/controls/RunHistoryPanel.tsx', () => ({
    RunHistoryPanel: () => <div>Mock Run History</div>,
}));

function setViewportWidth(width: number) {
    Object.defineProperty(window, 'innerWidth', {
        configurable: true,
        writable: true,
        value: width,
    });
    window.dispatchEvent(new Event('resize'));
}

function mockMatchMedia(matches = false) {
    Object.defineProperty(window, 'matchMedia', {
        writable: true,
        configurable: true,
        value: vi.fn().mockImplementation((query: string) => ({
            matches,
            media: query,
            onchange: null,
            addEventListener: vi.fn(),
            removeEventListener: vi.fn(),
            addListener: vi.fn(),
            removeListener: vi.fn(),
            dispatchEvent: vi.fn(),
        })),
    });
}

function makeLiveSignal(step = 20): LiveTrainingSignal {
    return {
        model: { generationId: 7, revision: step, step, epoch: 2 },
        dataset: {
            generatorVersion: 2,
            datasetKey: INITIAL_PREPARED.identities.datasetKey,
            trainCount: 210,
            testCount: 90,
        },
        objectiveKey: INITIAL_PREPARED.identities.objectiveKey,
        basis: {
            kind: 'mini-batch-ema',
            alpha: 0.1,
            latestBatchSize: 10,
            throughStep: step,
        },
        dataLoss: 0.4,
    };
}

function makeEvaluation(step = 20): PairedEvaluation {
    const model = { generationId: 7, revision: step, step, epoch: 2 };
    const dataset = makeLiveSignal(step).dataset;
    return {
        evaluationId: 4,
        trigger: 'cadence',
        model,
        dataset,
        objectiveKey: INITIAL_PREPARED.identities.objectiveKey,
        train: {
            basis: { kind: 'full-split', split: 'train', sampleCount: 210, populationCount: 210 },
            values: { dataLoss: 0.2, accuracy: 0.8 },
        },
        test: {
            basis: { kind: 'full-split', split: 'test', sampleCount: 90, populationCount: 90 },
            values: { dataLoss: 0.6, accuracy: 0.7 },
        },
        objective: { regularizationPenalty: 0.01, trainTotalObjective: 0.21 },
    };
}

async function makeAdvancedPrepared(): Promise<PreparedExperimentDocumentV2> {
    const result = await prepareExperimentDocument({
        ...INITIAL_PREPARED.document,
        recipe: {
            ...INITIAL_PREPARED.document.recipe,
            training: {
                ...INITIAL_PREPARED.document.recipe.training,
                schedule: { kind: 'step', interval: 17, gamma: 0.63 },
                optimizer: { kind: 'sgd-momentum', momentum: 0.81 },
                gradientClipping: {
                    kind: 'global-norm',
                    maximumNorm: 2.5,
                    scope: 'total-objective-gradient',
                },
            },
        },
    });
    if (!result.ok) throw new Error('advanced app-shell fixture must prepare');
    return result.value;
}

describe('App shell integration', () => {
    beforeEach(() => {
        window.localStorage.clear();
        mockMatchMedia(false);
        setViewportWidth(1280);
        trainingMock.play.mockReset();
        trainingMock.pause.mockReset();
        trainingMock.step.mockReset();
        trainingMock.reset.mockReset();
        trainingMock.restoreCheckpoint.mockReset();

        usePlaygroundStore.setState({
            access: { status: 'ready', prepared: INITIAL_PREPARED },
            preparation: { status: 'ready', requestId: 0, issues: [] },
        });

        useTrainingStore.getState().resetEvidence();
        useTrainingStore.setState({
            status: 'idle',
            datasetStatus: 'ready',
            datasetError: null,
            evidenceGenerationId: 7,
            trainedRecipe: null,
            trainedRecipeFingerprint: null,
            trainedRecipeRecordedAt: null,
            trainedRecipeSource: null,
            trainPoints: [],
            testPoints: [],
            stepsPerFrame: 5,
            pendingConfigSource: null, featuresConfigLoading: false, trainingConfigLoading: false, presetConfigLoading: false,
            dataConfigLoading: false,
            networkConfigLoading: false,
            configError: null,
            configErrorSource: null,
            workerError: null,
            pauseReason: null,
        });

        useLayoutStore.setState({
            destination: 'playground', lab: null, setupTab: 'dataset', inspectTab: 'trace',
            activeLessonId: null,
            activeLessonStepIndex: null,
        });
        useExperimentMemoryStore.setState({
            hydrationStatus: 'ready',
            records: Object.freeze([]),
            rejectedRecords: Object.freeze([]),
            incompatibleEnvelope: null,
            legacyRaw: null,
            legacyNoticeDismissed: false,
            persistenceError: null,
            pendingSave: null,
        });
    });

    it.each([null, ...LAB_SECTIONS])('has no axe violations with the Lab at %s', async (lab) => {
        useLayoutStore.setState({ lab });
        const { container } = render(<App />);
        if (lab === 'numbers') await screen.findByText('Mock Loss Chart');
        if (lab === 'hood') await screen.findByText('Mock Inspection');
        if (lab === 'saved') await screen.findByText('Mock Run History');
        if (lab === 'code') await screen.findByText('Mock Code Export');
        expect((await axe(container)).violations).toEqual([]);
    });

    it('keeps header controls in logical keyboard order', async () => {
        const user = userEvent.setup(); render(<App />);
        for (const element of [
            screen.getByRole('link', {name:'Skip to main content'}),
            screen.getByRole('button', {name:'Play'}),
            screen.getByRole('button', {name:'Lab'}),
            screen.getByRole('button', {name:'Share'}),
            screen.getByRole('button', {name:'More'}),
        ]) { await user.tab(); expect(element).toHaveFocus(); }
    });

    it('opens help from the More menu by keyboard and restores focus after closing', async () => {
        const user = userEvent.setup(); render(<App />);
        const trigger = screen.getByRole('button', {name:'More'});
        await user.click(trigger);
        expect(screen.getByRole('menuitem', {name:'Lessons'})).toHaveFocus();
        await user.keyboard('{ArrowDown}');
        expect(screen.getByRole('menuitem', {name:'Shortcuts & help'})).toHaveFocus();
        await user.keyboard('{Enter}');
        const dialog = screen.getByRole('dialog', {name:'Shortcuts & help'});
        expect(dialog).toHaveFocus();
        await user.click(within(dialog).getByRole('button', {name:'Close Shortcuts & help'}));
        expect(trigger).toHaveFocus();
    });

    it('reaches every tool from Play and asks only for the evidence on screen', async () => {
        setViewportWidth(1000);
        const user = userEvent.setup(); render(<App />);
        const demand = () => usePlaygroundStore.getState().demand;
        expect(demand()).toMatchObject({needDecisionBoundary:true,needNeuronGrids:true,needConfusionMatrix:false});

        const labButton = screen.getByRole('button', {name:'Lab'});
        expect(labButton).toHaveAttribute('aria-expanded', 'false');
        await user.click(labButton);
        expect(labButton).toHaveAttribute('aria-expanded', 'true');
        for (const name of ['Choose a pattern', 'Shape the network', 'Shape the learning process']) {
            expect(screen.getByRole('heading', { name })).toBeVisible();
        }
        expect(screen.getByText('Start from a preset')).toBeVisible();
        expect(demand()).toMatchObject({needDecisionBoundary:false,needNeuronGrids:false});

        await user.click(screen.getByRole('tab', {name:'Numbers'}));
        await screen.findByText('Mock Loss Chart');
        for (const name of ['Learning progress', 'Prediction', 'Errors & confusion']) expect(screen.getByRole('heading', { name })).toBeVisible();
        expect(await screen.findByText('Mock Confusion Matrix')).toBeVisible();
        expect(demand()).toMatchObject({needDecisionBoundary:true,needConfusionMatrix:true,needNeuronGrids:false});

        await user.click(screen.getByRole('tab', {name:'Under the hood'}));
        await screen.findByText('Mock Inspection');
        expect(demand()).toMatchObject({needLayerStats:true,needActivationHistograms:false});
        act(() => useLayoutStore.getState().setInspectTab('activations'));
        expect(demand().needActivationHistograms).toBe(true);
        for (const [group, option, state] of [['Topology view mode', 'Activations', { graphView: 'activations' }], ['Edge filter', 'Show only strong edges', { edgeFilter: 'strong' }]] as const) {
            const button = within(screen.getByRole('group', { name: group })).getByRole('button', { name: option });
            await user.click(button);
            expect(button).toHaveAttribute('aria-pressed', 'true');
            expect(useLayoutStore.getState()).toMatchObject(state);
        }

        await user.click(screen.getByRole('button', { name: 'Share' }));
        expect(await screen.findByText('Mock Code Export')).toBeVisible();
        expect(await screen.findByText('Mock Config Panel')).toBeVisible();

        await user.click(screen.getByRole('tab', {name:'Saved'}));
        expect(await screen.findByText('Mock Run History')).toBeVisible();
        expect(screen.getByRole('heading', {name:'Session checkpoints'})).toBeVisible();
        expect(demand()).toMatchObject({needDecisionBoundary:false,needNeuronGrids:false,needLayerStats:false,needActivationHistograms:false,needConfusionMatrix:false});

        await user.click(screen.getByRole('button', {name:'More'}));
        await user.click(screen.getByRole('menuitem', {name:'Lessons'}));
        expect(await screen.findByRole('combobox', {name:'Guided lesson'})).toBeVisible();
        await user.click(screen.getByRole('button', {name:'Play'}));
        expect(screen.getByText('Mock Topology Graph')).toBeVisible();
        expect(useLayoutStore.getState()).toMatchObject({destination:'playground',lab:null});
    });

    it('guards a draft on every way out of Setup and cancels all unsubmitted edits together', async () => {
        const user = userEvent.setup(); render(<App />);
        const access = usePlaygroundStore.getState().access;
        await user.click(screen.getByRole('button', {name:'Lab'}));
        await user.clear(screen.getByLabelText('Samples')); await user.type(screen.getByLabelText('Samples'),'600');
        const exits = [
            () => user.click(screen.getByRole('tab', {name:'Numbers'})),
            () => user.click(screen.getByRole('button', {name:'Play'})),
            () => user.click(screen.getByRole('button', {name:'Lab'})),
            () => user.click(screen.getByRole('button', {name:'Close Lab'})),
            () => user.click(screen.getByRole('button', {name:'Share'})),
            async () => { await user.click(screen.getByRole('button', {name:'More'})); await user.click(screen.getByRole('menuitem', {name:'Lessons'})); },
        ];
        for (const leave of exits) {
            await leave();
            const dialog = screen.getByRole('alertdialog', {name:'Apply your setup changes?'});
            await user.click(within(dialog).getByRole('button', {name:'Stay'}));
            expect(useLayoutStore.getState()).toMatchObject({destination:'playground',lab:'setup'});
            expect(screen.getByLabelText('Samples')).toHaveValue('600');
        }
        await user.click(screen.getByRole('button', {name:'Close Lab'}));
        await user.click(within(screen.getByRole('alertdialog')).getByRole('button', {name:'Discard changes'}));
        expect(useLayoutStore.getState().lab).toBeNull();
        expect(usePlaygroundStore.getState().access).toBe(access);
        expect(trainingMock.reset).not.toHaveBeenCalled();
    });

    it('shows the prediction above the network on a phone, and the Lab beside Play only where both fit', async () => {
        setViewportWidth(390);
        const user = userEvent.setup(); render(<App />);
        const access = usePlaygroundStore.getState().access;
        const order = () => screen.getByText('Mock Boundary').compareDocumentPosition(screen.getByText('Mock Topology Graph')) & Node.DOCUMENT_POSITION_FOLLOWING;
        expect(order()).toBeTruthy();
        expect(screen.queryByRole('heading', {name:'The dots'})).not.toBeInTheDocument();
        await user.click(screen.getByRole('button', {name:'Lab'}));
        expect(screen.queryByText('Mock Topology Graph')).not.toBeInTheDocument();
        expect(screen.getByRole('button', {name:'Play training'})).toBeVisible();
        act(() => setViewportWidth(1440));
        expect(await screen.findByText('Mock Topology Graph')).toBeVisible();
        expect(screen.getByRole('complementary', {name:'Lab'})).toBeVisible();
        await user.click(screen.getByRole('button', {name:'Close Lab'}));
        expect(screen.getByRole('heading', {name:'The dots'})).toBeVisible();
        expect(order()).toBeFalsy();
        expect(usePlaygroundStore.getState().access).toBe(access);
        for (const command of Object.values(trainingMock)) expect(command).not.toHaveBeenCalled();
    });

    it('preserves all scientific identities, checkpoints, saved records and URL across themes and navigation', async () => {
        const user = userEvent.setup();
        const prepared = await makeAdvancedPrepared();
        const liveSignal = {...makeLiveSignal(), dataset:{...makeLiveSignal().dataset,datasetKey:prepared.identities.datasetKey}, objectiveKey:prepared.identities.objectiveKey};
        const latestEvaluation = {...makeEvaluation(), dataset:liveSignal.dataset,objectiveKey:prepared.identities.objectiveKey};
        const timeline = {checkpoints:[{id:11,step:20,epoch:2,trainDataLoss:.2,testDataLoss:.6,label:'Step20'}],maxCheckpoints:12,evictedCount:0,liveCheckpointId:11,restoredCheckpointId:11};
        const records = Object.freeze([{id:'saved-run-sentinel'}]) as never;
        usePlaygroundStore.setState({access:{status:'ready',prepared}});
        useTrainingStore.setState({status:'paused',pauseReason:'manual',trainedRecipe:prepared.document.recipe,trainedRecipeFingerprint:prepared.identities.recipeFingerprint,latestLiveSignal:liveSignal,latestEvaluation,checkpointTimeline:timeline});
        useExperimentMemoryStore.setState({records});
        useLayoutStore.setState({codeExportTab:'numpy'});
        window.history.replaceState(null,'',encodeExperimentUrl(prepared.document));
        const hash = window.location.hash;
        render(<App />);
        for (const preference of ['Dark','Light','System colors']) {
            await user.click(screen.getByRole('button',{name:'More'}));
            await user.click(screen.getByRole('menuitemradio',{name:preference}));
            expect(screen.getByRole('menuitemradio',{name:preference})).toHaveAttribute('aria-checked','true');
            await user.keyboard('{Escape}');
            for (const lab of [null, ...LAB_SECTIONS]) {
                act(() => { if (lab) useLayoutStore.getState().openLab(lab); else useLayoutStore.getState().closeLab(); });
                const state = useTrainingStore.getState();
                expect(state.latestLiveSignal).toBe(liveSignal); expect(state.latestEvaluation).toBe(latestEvaluation);
                expect(state.checkpointTimeline).toBe(timeline); expect(state.trainedRecipe).toBe(prepared.document.recipe);
                expect(state.status).toBe('paused'); expect(state.pauseReason).toBe('manual');
                expect(usePlaygroundStore.getState().access).toEqual({status:'ready',prepared});
                expect(useExperimentMemoryStore.getState().records).toBe(records);
                expect(useLayoutStore.getState().codeExportTab).toBe('numpy'); expect(window.location.hash).toBe(hash);
            }
        }
        for (const command of Object.values(trainingMock)) expect(command).not.toHaveBeenCalled();
    });
});
