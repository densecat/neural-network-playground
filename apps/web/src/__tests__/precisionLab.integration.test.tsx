import { beforeEach, afterEach, describe, expect, it, vi } from 'vitest';
import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { PREPARED_PRESETS, encodeExperimentUrl } from '@nn-playground/shared';
import App from '../App.tsx';
import { LAB_SECTIONS } from '../productShell/atelierTypes.ts';
import { useLayoutStore } from '../store/useLayoutStore.ts';
import { useTrainingStore } from '../store/useTrainingStore.ts';
import { usePlaygroundStore } from '../store/usePlaygroundStore.ts';
import { useExperimentMemoryStore } from '../store/experimentMemoryStore.ts';
import * as frames from '../worker/frameBuffer.ts';
import type { NetworkSelectionController } from '../components/visualization/useNetworkSelectionController.ts';

const mountedTraining = vi.hoisted(() => vi.fn());
vi.mock('../hooks/useTraining.ts', async () => {
    const { useEffect } = await import('react');
    return { useTraining: () => {
        useEffect(() => { mountedTraining(); }, []);
        return { play: vi.fn(), pause: vi.fn(), step: vi.fn(), reset: vi.fn(), restoreCheckpoint: vi.fn() };
    } };
});
// Only the paint boundary is substituted. App, controllers, stores, shell and deck are real.
vi.mock('../components/visualization/NetworkGraph.tsx', () => ({ NetworkGraph: ({ selectionController }: { selectionController?: NetworkSelectionController }) =>
    <button onClick={() => selectionController?.commands.selectNode({ layerIdx: 1, nodeIdx: 0 })}>Select graph neuron</button> }));
vi.mock('../components/visualization/DecisionBoundaryCanvas.tsx', () => ({ DecisionBoundaryCanvas: () => <canvas data-decision-boundary-canvas aria-label="Live boundary paint" /> }));
const prepared = PREPARED_PRESETS.find((preset) => preset.id === 'xor-hidden')!.prepared;

describe('Signal Atelier production composition', () => {
    beforeEach(() => {
        localStorage.clear(); mountedTraining.mockClear();
        window.history.replaceState(null, '', encodeExperimentUrl(prepared.document));
        usePlaygroundStore.setState({ access: { status: 'ready', prepared }, preparation: { status: 'ready', requestId: 0, issues: [] } });
        useLayoutStore.setState({ destination:'playground',lab:null,setupTab:'dataset',inspectTab:'trace',activeLessonId:null,codeExportTab: 'numpy' });
        useTrainingStore.getState().resetEvidence();
        useTrainingStore.setState({ status: 'paused', datasetStatus: 'ready', datasetError: null, evidenceGenerationId: 7, paramsVersion: 1, neuronGridsVersion: 1, workerError: null, pendingConfigSource: null, trainedRecipe: prepared.document.recipe, trainedRecipeFingerprint: prepared.identities.recipeFingerprint });
        window.innerWidth = 1000; window.innerHeight = 900;
        useExperimentMemoryStore.setState({ hydrationStatus: 'ready', records: Object.freeze([]), rejectedRecords: Object.freeze([]), incompatibleEnvelope: null, pendingSave: null });
        const layers = [prepared.compiled.network.inputSize, ...prepared.compiled.network.hiddenLayers, prepared.compiled.network.outputSize];
        const count = layers.slice(1).reduce((sum, n) => sum + n, 0);
        vi.spyOn(frames, 'getFrameBuffer').mockReturnValue({ ...frames.getFrameBuffer(),
            weightLayout: { layerSizes: layers },
            weights: new Float32Array(layers.slice(1).reduce((sum, n, i) => sum + n * layers[i], 0)).fill(1),
            biases: new Float32Array(count).fill(2),
            parameterProvenance: { model: { generationId: 7, revision: 10, step: 10, epoch: 1 }, recipeFingerprint: prepared.identities.recipeFingerprint },
        });
    });
    afterEach(() => vi.restoreAllMocks());

    it('mounts one live boundary only in views that need it while keeping the model owner alive', async () => {
        const user = userEvent.setup();
        const { container } = render(<App />);
        expect(container.querySelectorAll('[data-decision-boundary-canvas]')).toHaveLength(1);
        const live = (count: number) => {
            expect(container.querySelectorAll('[data-decision-boundary-canvas]')).toHaveLength(count);
            expect(usePlaygroundStore.getState().demand.needDecisionBoundary).toBe(count === 1);
        };
        // Below 1200px the Lab takes the place of Play.
        await user.click(screen.getByRole('button', {name:'Lab'})); live(0);
        await user.click(screen.getByRole('tab', {name:'Numbers'})); live(1);
        await user.click(screen.getByRole('tab', {name:'Under the hood'})); live(0);
        await user.click(screen.getByRole('button', {name:'Play'})); live(1);
        // Beside it, the picture on Play is the only one.
        act(() => { window.innerWidth = 1440; window.dispatchEvent(new Event('resize')); });
        await user.click(screen.getByRole('button', {name:'Lab'}));
        await waitFor(() => expect(screen.getByRole('region', {name:'Network'})).toBeInTheDocument());
        live(1);
        await user.click(screen.getByRole('tab', {name:'Numbers'})); live(1);
        expect(mountedTraining).toHaveBeenCalledTimes(1);
    });

    it('keeps graph selection and scientific state while the Lab opens and closes', async () => {
        const user = userEvent.setup(); render(<App />);
        const url = window.location.href;
        const access = usePlaygroundStore.getState().access;
        const runtime = useTrainingStore.getState();
        await user.click(screen.getByRole('button', {name:'Select graph neuron'}));
        expect(screen.getByRole('region', {name:'Selected neuron details'})).toHaveTextContent('Weights at step 10');
        for (const section of LAB_SECTIONS) {
            act(() => { useLayoutStore.getState().openLab(section); });
            expect(screen.queryByRole('region', {name:'Selected neuron details'})).not.toBeInTheDocument();
            act(() => useLayoutStore.getState().closeLab());
            expect(screen.getByRole('region', {name:'Selected neuron details'})).toHaveTextContent('2.000');
            expect(useTrainingStore.getState()).toBe(runtime); expect(usePlaygroundStore.getState().access).toBe(access);
            expect(window.location.href).toBe(url); expect(useLayoutStore.getState().codeExportTab).toBe('numpy');
        }
        await user.click(screen.getByRole('button',{name:'Clear selection'}));
        expect(screen.queryByRole('region',{name:'Selected neuron details'})).not.toBeInTheDocument();
        expect(mountedTraining).toHaveBeenCalledTimes(1);
    });

    it('opens Setup and the prediction controls without changing the recipe', async () => {
        const user = userEvent.setup(); render(<App />);
        const access = usePlaygroundStore.getState().access;
        await user.click(screen.getByRole('button', {name:'Lab'}));
        expect(screen.getByRole('heading', {name:'Choose a pattern'})).toBeInTheDocument();
        await user.click(screen.getByRole('tab', {name:'Numbers'}));
        expect(screen.getByRole('checkbox', {name:'Show test data'})).toBeInTheDocument();
        await user.click(screen.getByRole('button', {name:'Close Lab'}));
        expect(screen.getByRole('button', {name:'Select graph neuron'})).toBeInTheDocument();
        expect(usePlaygroundStore.getState().access).toBe(access);
    });
});
