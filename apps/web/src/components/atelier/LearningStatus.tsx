import { usePlaygroundStore } from '../../store/usePlaygroundStore.ts';
import { useTrainingStore } from '../../store/useTrainingStore.ts';
import { metricHistoryBuffer } from '../../store/metricHistoryBuffer.ts';
import { describeLearning } from './describeLearning.ts';

/** Not a live region: it can change while training, and the announcer already reports training changes. */
export function LearningStatus() {
    useTrainingStore((state) => state.evaluationHistoryVersion);
    const kind = usePlaygroundStore((state) => state.access.status === 'ready' ? state.access.prepared.document.recipe.task.kind : null);
    const classes = kind === 'regression' ? null : kind === 'multiclass-classification' ? 3 : 2;
    return <p className="atelier-learning-status">{describeLearning(metricHistoryBuffer.read().evaluationHistory, classes)}</p>;
}
