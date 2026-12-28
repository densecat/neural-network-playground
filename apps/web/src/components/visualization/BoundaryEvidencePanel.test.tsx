import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';
import { PREPARED_PRESETS } from '@nn-playground/shared';
import { usePlaygroundStore } from '../../store/usePlaygroundStore.ts';
import { BoundaryEvidencePanel } from './BoundaryEvidencePanel.tsx';
import { useDecisionBoundaryController } from './useDecisionBoundaryController.ts';
import { useTrainingStore } from '../../store/useTrainingStore.ts';
import { resetFrameBuffer, updateFrameBuffer } from '../../worker/frameBuffer.ts';
function Harness() { return <BoundaryEvidencePanel controller={useDecisionBoundaryController()} />; }
it('describes three-class confidence and flat winning regions when discretized', async () => {
    const prepared = PREPARED_PRESETS.find((entry) => entry.id === 'three-class-clusters')!.prepared;
    await usePlaygroundStore.getState().replaceDocument(prepared.document);
    await act(async () => { await usePlaygroundStore.getState().editView((view) => ({ ...view, discretizeOutput: false })); });
    render(<Harness />);
    expect(screen.getByText(/color strength indicating winning-class confidence/)).toBeInTheDocument();
    expect(screen.queryByText(/negative blue|positive orange/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByLabelText('Discretize output'));
    await waitFor(() => expect(screen.getByText(/flat winning-class regions for Class 0, Class 1, and Class 2/)).toBeInTheDocument());
});

describe.each([
    ['binary', 'xor-hidden'],
    ['three-class', 'three-class-clusters'],
    ['regression', 'regression-plane'],
])('map population for a %s recipe', (task, id) => {
    beforeEach(async () => {
        const prepared = PREPARED_PRESETS.find((entry) => entry.id === id)!.prepared;
        await usePlaygroundStore.getState().replaceDocument(prepared.document);
        await usePlaygroundStore.getState().editView((view) => ({ ...view, showTestData: false }));
        resetFrameBuffer();
        updateFrameBuffer({
            gridSize: 2,
            outputGrid: new Float32Array([0, 0.25, 0.75, 1]),
            multiclassClassGrid: new Uint8Array([0, 1, 2, 2]),
            multiclassConfidenceGrid: new Float32Array([0.9, 0.62, 0.74, 0.58]),
            multiclassBoundaryLayout: { gridSize: 2, classCount: 3, classLabels: [0, 1, 2] },
        });
        useTrainingStore.setState({
            trainPoints: [{ x: 0, y: 0, label: 1 }],
            testPoints: [{ x: 0.5, y: 0.5, label: 0 }],
        });
    });

    const hint = /Test points are hidden; turn on Show test data/;

    it('names the training points and points to the existing control without using it', async () => {
        render(<Harness />);
        expect(screen.getByText(/^Map: training points\./)).toHaveTextContent(hint);
        expect(screen.getByLabelText('Show test data')).not.toBeChecked();

        fireEvent.click(screen.getByLabelText('Show test data'));
        await waitFor(() => expect(screen.getByText('Map: training and test points.')).toBeInTheDocument());
        expect(screen.queryByText(hint)).not.toBeInTheDocument();
    });

    it('includes test points in Split mode without changing the shared option', () => {
        render(<Harness />);
        fireEvent.click(screen.getByRole('button', { name: 'Split' }));
        expect(screen.getByText('Map: training and test points.')).toBeInTheDocument();
        expect(screen.queryByText(hint)).not.toBeInTheDocument();
        expect(screen.getByLabelText('Show test data')).not.toBeChecked();
    });

    if (task !== 'regression') {
        it('explains error marks once, for the population on the map', async () => {
            render(<Harness />);
            fireEvent.click(screen.getByRole('button', { name: 'Errors' }));
            const map = screen.getByText(/^Map: crossed circles mark training points whose predicted class does not match the label\./);
            expect(map).toHaveTextContent(hint);
            expect(screen.getAllByText(/training points/)).toHaveLength(1);

            fireEvent.click(screen.getByLabelText('Show test data'));
            await waitFor(() => expect(screen.getByText('Map: crossed circles mark training and test points whose predicted class does not match the label.')).toBeInTheDocument());
        });
    }
});

it('says nothing about plotted points when there is no map', () => {
    useTrainingStore.setState({ trainPoints: [], testPoints: [] });
    render(<Harness />);
    expect(screen.queryByText(/^Map:/)).not.toBeInTheDocument();
});

it('separates thousands in the prediction grid step', async () => {
    const prepared = PREPARED_PRESETS.find((entry) => entry.id === 'xor-hidden')!.prepared;
    await usePlaygroundStore.getState().replaceDocument(prepared.document);
    resetFrameBuffer();
    updateFrameBuffer({
        gridSize: 2,
        outputGrid: new Float32Array([0, 0.25, 0.75, 1]),
        decisionBoundaryProvenance: {
            model: { generationId: 1, revision: 9750, step: 9750, epoch: 97 },
            dataset: { generatorVersion: 1, datasetKey: prepared.identities.datasetKey, trainCount: 1, testCount: 1 },
            objectiveKey: 'o',
            basis: { kind: 'prediction-grid', pointCount: 4, domain: [-1, 1, -1, 1] },
        },
    });
    useTrainingStore.setState({ evidenceGenerationId: 1, trainPoints: [{ x: 0, y: 0, label: 1 }] });
    render(<Harness />);
    expect(screen.getByText(/Prediction grid at model step 9,750\./)).toBeInTheDocument();
});
