import { memo } from 'react';
import { ConceptHelp } from '../common/ConceptHelp.tsx';
import type { DecisionBoundaryController } from './useDecisionBoundaryController.ts';
import type { DecisionOverlayMode } from './decisionBoundaryModel.ts';

const MODES: readonly [DecisionOverlayMode, string][] = [
    ['none', 'Output'], ['uncertainty', 'Uncertain'], ['misclassification', 'Errors'], ['split', 'Split'],
];

/** Detailed controls intentionally contain no canvas or second model subscription. */
export const BoundaryEvidencePanel = memo(function BoundaryEvidencePanel({ controller }: { readonly controller: DecisionBoundaryController }) {
    const { model, taskKind, commands, showHelp, showTestData, discretize, overlayMode, overlayCopy } = controller;
    const hasMap = model.kind !== 'empty' && model.kind !== 'unavailable';
    const mapShowsTest = showTestData || overlayMode === 'split';
    const hiddenTestHint = mapShowsTest ? '' : ' Test points are hidden; turn on Show test data to include them.';
    // In Errors mode one sentence names the population and explains the marks.
    const population = overlayMode === 'misclassification'
        ? `Map: rings mark ${mapShowsTest ? 'training and test' : 'training'} points whose predicted class does not match the label.`
        : `Map: ${mapShowsTest ? 'training and test' : 'training'} points.`;
    return <section aria-label="Prediction controls">
        <div className="precision-boundary-details">
            {showHelp && <div className="decision-boundary-concept"><span>Decision boundary</span><ConceptHelp conceptId="decision-boundary" className="concept-help--block" /></div>}
            {/* Controls first: the sentences below change length and would move them. */}
            <label className="checkbox-row"><input type="checkbox" checked={showTestData} onChange={(e) => { void commands.setShowTestData(e.currentTarget.checked); }} />Show test data</label>
            {taskKind !== 'regression' && <label className="checkbox-row"><input type="checkbox" checked={discretize} onChange={(e) => { void commands.setDiscretize(e.currentTarget.checked); }} />Discretize output</label>}
            <div className="decision-overlay-controls" aria-label="Decision overlay controls">
                {MODES.filter(([mode]) => taskKind !== 'regression' || mode === 'none' || mode === 'split').map(([mode, label]) => <button key={mode} type="button" aria-pressed={overlayMode === mode} onClick={() => commands.setOverlayMode(mode)}>{label}</button>)}
            </div>
            {model.kind !== 'empty' && model.kind !== 'unavailable' && <p>{model.provenance ? `Prediction grid at model step ${model.provenance.model.step.toLocaleString()}. A sampled field, not a full-split evaluation.` : 'Prediction grid provenance is not yet available.'}</p>}
            {hasMap && <p aria-live="polite">{population + hiddenTestHint}</p>}
            <p className="decision-overlay-note" aria-live="polite">{taskKind === 'regression' ? 'Continuous predictions and numerical target values. Test points have a dark outline.' : taskKind === 'multiclass-classification' && overlayMode === 'uncertainty' ? 'Winning-class confidence across all three classes; lower values indicate ambiguous regions.' : taskKind === 'multiclass-classification' && overlayMode === 'none' ? discretize ? 'Output mode shows flat winning-class regions for Class 0, Class 1, and Class 2.' : 'Output mode shows the winning class across all three classes, with color strength indicating winning-class confidence.' : overlayMode === 'misclassification' && hasMap ? '' : overlayCopy.description}</p>
            {(model.kind === 'empty' || model.kind === 'unavailable') ? <p>{model.description}</p> : model.accessibleDescription !== overlayCopy.description && <p>{model.accessibleDescription}</p>}
        </div>
    </section>;
});
