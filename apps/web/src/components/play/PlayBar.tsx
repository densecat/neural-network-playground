import { useLayoutEffect, useMemo, useRef } from 'react';
import type { EvaluationPoint } from '@nn-playground/shared';
import type { TrainingHook } from '../../hooks/useTraining.ts';
import { metricHistoryBuffer } from '../../store/metricHistoryBuffer.ts';
import { useTrainingStore, type TrainingStore } from '../../store/useTrainingStore.ts';
import { usePlaygroundStore } from '../../store/usePlaygroundStore.ts';
import { selectCheckpointBranchComplete, selectScientificEvidence } from '../../store/evidenceSelectors.ts';
import { getTrainingLifecycleUi } from '../controls/trainingLifecycle.ts';
import { Icon } from '../atelier/ui.tsx';

export function getTrainingUnavailableReason(
    { datasetStatus, evidenceGenerationId, workerError, pendingConfigSource, runtimeSyncPending }: Pick<TrainingStore, 'datasetStatus' | 'evidenceGenerationId' | 'workerError' | 'pendingConfigSource' | 'runtimeSyncPending'>,
    preparing: boolean,
): string | null {
    if (datasetStatus === 'error' || workerError) return 'Training unavailable';
    if (preparing) return 'Preparing the experiment…';
    if (pendingConfigSource) return 'Applying configuration…';
    if (datasetStatus !== 'ready' || evidenceGenerationId === null) return 'Preparing the model and dataset…';
    if (runtimeSyncPending) return 'Updating the model…';
    return null;
}

// Very large values switch notation so the reserved width always holds.
const error = (value: number) => !Number.isFinite(value) ? '—' : Math.abs(value) < 1000 ? value.toFixed(3) : value.toExponential(1);
// Rounded down, so 100% means every unseen dot is right.
const percent = (value: number) => `${Math.floor(value * 100 + 1e-9)}%`;

const CURVE_POINTS = 120;

/** SVG points for test loss in a 100 × 30 box, thinned to a fixed budget. */
export function curvePoints(evaluations: readonly EvaluationPoint[]): string {
    const stride = Math.ceil(evaluations.length / CURVE_POINTS);
    const points = evaluations.filter((point, index) => (index % stride === 0 || index === evaluations.length - 1) && Number.isFinite(point.test.values.dataLoss));
    if (points.length < 2) return '';
    const start = points[0].model.step;
    const span = points[points.length - 1].model.step - start || 1;
    const highest = Math.max(...points.map((point) => point.test.values.dataLoss)) || 1;
    return points.map((point) => `${((point.model.step - start) / span * 100).toFixed(1)},${(29 - point.test.values.dataLoss / highest * 28).toFixed(1)}`).join(' ');
}

function Curve() {
    const version = useTrainingStore((s) => s.evaluationHistoryVersion);
    const points = useMemo(() => { void version; return curvePoints(metricHistoryBuffer.read().evaluationHistory); }, [version]);
    return <figure className="play-curve">
        <svg viewBox="0 0 100 30" preserveAspectRatio="none" aria-hidden="true"><polyline points={points} fill="none" stroke="currentColor" strokeWidth="2" vectorEffect="non-scaling-stroke" /></svg>
        <figcaption title="Test loss. The full chart is in Lab, under Numbers.">How wrong it is</figcaption>
    </figure>;
}

export function PlayBar({ training }: { training: TrainingHook }) {
    const status = useTrainingStore((s) => s.status);
    const pauseReason = useTrainingStore((s) => s.pauseReason);
    const pendingConfigSource = useTrainingStore((s) => s.pendingConfigSource);
    const live = useTrainingStore((s) => s.latestLiveSignal);
    const evaluation = useTrainingStore((s) => s.latestEvaluation);
    const model = useMemo(() => selectScientificEvidence({ latestLiveSignal: live, latestEvaluation: evaluation }).currentModel, [live, evaluation]);
    const test = evaluation?.test.values;
    const stepsPerFrame = useTrainingStore((s) => s.stepsPerFrame);
    const setStepsPerFrame = useTrainingStore((s) => s.setStepsPerFrame);
    const preparing = usePlaygroundStore((s) => s.preparation.status === 'preparing');
    const unavailableReason = useTrainingStore((s) => getTrainingUnavailableReason(s, preparing));
    const branchComplete = useTrainingStore(selectCheckpointBranchComplete);
    const regression = usePlaygroundStore((s) => s.access.status === 'ready' && s.access.prepared.document.recipe.task.kind === 'regression');
    const lifecycle = getTrainingLifecycleUi({ status, pauseReason, pendingConfigSource });
    const running = status === 'running';
    const blocked = unavailableReason !== null;
    const branchFinished = branchComplete && pauseReason === 'max-steps';
    const bar = useRef<HTMLElement>(null);
    // Sticky footers and scrolling to a focused field must clear the bar, whose height depends on the browser's fonts.
    useLayoutEffect(() => {
        const element = bar.current;
        if (!element || typeof ResizeObserver === 'undefined') return;
        const root = document.documentElement;
        const observer = new ResizeObserver(() => root.style.setProperty('--play-bar-height', `${element.offsetHeight}px`));
        observer.observe(element);
        return () => { observer.disconnect(); root.style.removeProperty('--play-bar-height'); };
    }, []);
    return <section ref={bar} className="play-bar" aria-label="Training controls" data-status={status} data-model-step={model?.step ?? 0} data-model-generation={model?.generationId} data-model-revision={model?.revision} data-lesson-target="transport">
        <div className="play-bar-buttons">
            <button type="button" className="atelier-primary play-button" aria-label={running ? 'Pause training' : 'Play training'} disabled={!running && (blocked || branchComplete)} onClick={running ? training.pause : training.play}><Icon name={running ? 'pause' : 'play'} size={24} /></button>
            <button type="button" className="atelier-icon-button" aria-label="Run one training step" title="One step" disabled={running || blocked || branchComplete} onClick={training.step}><Icon name="step" /></button>
            <button type="button" className="atelier-icon-button" aria-label="Reset training" title="Start over: forgets everything it learned" disabled={blocked} onClick={training.reset}><Icon name="reset" /></button>
            <select aria-label="Steps per frame" title="Speed" value={stepsPerFrame} onChange={(event) => setStepsPerFrame(Number(event.target.value))}>{[1,5,10,25,50].map((n) => <option key={n} value={n}>{n}×</option>)}</select>
        </div>
        {/* Deliberately not a live region: these values change many times a second. */}
        <dl className="play-score">
            <dt title={regression ? 'Test loss' : 'Test accuracy'}>{regression ? 'wrong on dots it never saw' : 'right on dots it never saw'}</dt>
            <dd>{!test ? '—' : regression ? error(test.dataLoss) : test.accuracy === undefined ? '—' : percent(test.accuracy)}</dd>
        </dl>
        <Curve />
        <div className="play-progress">
            <p><strong>{model?.step.toLocaleString() ?? 0}</strong> tries</p>
            <p role="status">{unavailableReason ?? (running ? 'Learning' : branchFinished ? 'Branch finished' : lifecycle.statusText ?? 'Ready')}</p>
        </div>
    </section>;
}
