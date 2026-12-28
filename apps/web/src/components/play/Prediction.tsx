import type { DatasetStatus, TrainingStore } from '../../store/useTrainingStore.ts';
import { BoundaryEvidencePanel } from '../visualization/BoundaryEvidencePanel.tsx';
import { DecisionBoundaryCanvas } from '../visualization/DecisionBoundaryCanvas.tsx';
import { usePlotExtent } from '../visualization/plotView.ts';
import type { DecisionBoundaryController } from '../visualization/useDecisionBoundaryController.ts';

export function selectDatasetPlotStatus({ datasetStatus, runtimeSyncPending }: Pick<TrainingStore, 'datasetStatus' | 'runtimeSyncPending'>): DatasetStatus {
    return datasetStatus === 'ready' && runtimeSyncPending ? 'loading' : datasetStatus;
}

export function DatasetPlotStatus({ className, status }: { className: string; status: Exclude<DatasetStatus, 'ready'> }) {
    return <div className={`${className} atelier-plot-state`}>
        {status === 'error'
            ? <p role="alert">The dataset could not be loaded.</p>
            : <p role="status">Loading dataset…</p>}
    </div>;
}

/** The picture on Play. `details` adds its Lab controls; `picture` is off where Play already shows it beside them. */
export function Prediction({ controller, picture = true, details = false }: { controller: DecisionBoundaryController; picture?: boolean; details?: boolean }) {
    const extent = usePlotExtent();
    return <>
        {picture && <DecisionBoundaryCanvas model={controller.model} extent={extent} />}
        {details && <BoundaryEvidencePanel controller={controller} />}
    </>;
}
