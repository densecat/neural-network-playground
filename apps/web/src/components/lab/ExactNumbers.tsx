import { useMemo } from 'react';
import { useTrainingStore } from '../../store/useTrainingStore.ts';
import { selectScientificEvidence } from '../../store/evidenceSelectors.ts';

export function ExactNumbers() {
    const live = useTrainingStore((s) => s.latestLiveSignal);
    const evaluation = useTrainingStore((s) => s.latestEvaluation);
    const evidence = useMemo(() => selectScientificEvidence({ latestLiveSignal: live, latestEvaluation: evaluation }), [live, evaluation]);
    const full = evidence.fullEvaluation;
    const metric = (value: number | undefined | null) => value == null || !Number.isFinite(value) ? '—' : value.toFixed(4);
    return <div>
        <dl className="atelier-metrics">
            <div><dt>Step</dt><dd>{evidence.currentModel?.step.toLocaleString() ?? '—'}<small>One update from one batch</small></dd></div>
            <div><dt>Epoch</dt><dd>{evidence.currentModel?.epoch ?? '—'}<small>Passes over the training samples</small></dd></div>
            <div><dt>Training loss</dt><dd>{metric(full?.trainDataLoss)}<small>{full ? `${full.trainSampleCount} training samples` : 'Awaiting full evaluation'}</small></dd></div>
            <div><dt>Test loss</dt><dd>{metric(full?.testDataLoss)}<small>{full ? `${full.testSampleCount} held-out samples` : 'Awaiting full evaluation'}</small></dd></div>
            {full?.testAccuracy !== undefined ? <div><dt>Test accuracy</dt><dd>{(full.testAccuracy * 100).toFixed(1)}%<small>Full held-out evaluation</small></dd></div> : <div><dt>Training objective</dt><dd>{metric(full?.trainingObjective)}<small>Data loss + regularization</small></dd></div>}
            <div><dt>Batch loss · EMA</dt><dd>{metric(evidence.batchTrend?.dataLoss)}<small>{evidence.batchTrend ? `Batch signal at step ${evidence.batchTrend.step.toLocaleString()}` : 'No batch signal yet'}</small></dd></div>
        </dl>
        {full && <p className="atelier-plot-caption atelier-evaluation-note">
            {/* The period stays in the same text node as the digits, so nothing follows them. */}
            <span>Full evaluation at step <span className="atelier-evaluation-step">{`${full.step.toLocaleString()}.`}</span></span>{' '}
            <span className="atelier-evaluation-basis">{evidence.evaluationAgeSteps ? `Current model is ${evidence.evaluationAgeSteps.toLocaleString()} steps ahead; these metrics describe the evaluated model.` : 'Evaluation matches the current step.'}</span>
        </p>}
    </div>;
}
