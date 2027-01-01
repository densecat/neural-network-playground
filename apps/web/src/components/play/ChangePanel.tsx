import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ALL_FEATURES } from '@nn-playground/engine';
import { MAX_HIDDEN_LAYERS } from '@nn-playground/shared';
import { usePlaygroundStore } from '../../store/usePlaygroundStore.ts';
import type { EditNetwork } from '../../store/editHistory.ts';
import { setNoise, stepHiddenLayerCount, switchDataset, toggleFeature, type ReadonlyExperimentRecipeV2 } from '../../store/recipeEdits.ts';
import { DATASETS } from '../controls/datasetLabels.ts';
import { deriveDatasetPreviewModel } from '../controls/datasetPreviewModel.ts';
import { DatasetPreviewCanvas } from '../controls/DatasetPreviewCanvas.tsx';
import { usePlotExtent } from '../visualization/plotView.ts';
import { InputPicture } from './InputPicture.tsx';
import './changePanel.css';

export interface ChangePanelProps { onEdit: EditNetwork; onClose(): void }

export function ChangePanel(props: ChangePanelProps) {
    const recipe = usePlaygroundStore((s) => s.access.status === 'ready' ? s.access.prepared.document.recipe : null);
    return recipe && <Panel recipe={recipe} {...props} />;
}

function Panel({ recipe, onEdit, onClose }: ChangePanelProps & { recipe: ReadonlyExperimentRecipeV2 }) {
    const panel = useRef<HTMLElement>(null);
    const { seed, noise } = recipe.data;
    const previews = useMemo(() => DATASETS.map(([datasetId, label]) => ({
        datasetId, label, model: deriveDatasetPreviewModel({ datasetId, seed, noise }),
    })), [seed, noise]);
    const extent = usePlotExtent();
    const active = recipe.inputs.featureIds;
    const layers = recipe.model.hiddenLayers.length;
    // On phones the tiles are one row that scrolls sideways. Setting scrollLeft leaves the page where it is.
    useLayoutEffect(() => {
        panel.current?.querySelectorAll<HTMLElement>('.change-tiles').forEach((row) => {
            const tile = row.querySelector<HTMLElement>('[aria-pressed="true"]');
            if (tile) row.scrollLeft = tile.offsetLeft - (row.clientWidth - tile.offsetWidth) / 2;
        });
    }, []);
    const close = () => {
        onClose();
        document.querySelector<HTMLElement>('[aria-controls="change-panel"]')?.focus();
    };
    return <section ref={panel} id="change-panel" aria-label="Change the experiment" className="change-panel"
        onKeyDown={(event) => { if (event.key === 'Escape') { event.preventDefault(); close(); } }}>
        <p>Changes restart the network.</p>
        <div className="change-dots">
            <h2>Dots</h2>
            <div className="change-tiles">
                {previews.map(({ datasetId, label, model }) => <button type="button" key={datasetId} className="change-tile"
                    aria-pressed={recipe.task.dataset === datasetId}
                    onClick={() => { if (recipe.task.dataset !== datasetId) onEdit((r) => switchDataset(r, datasetId)); }}>
                    <span className="change-picture"><DatasetPreviewCanvas model={model} /></span>
                    <span>{label}</span>
                </button>)}
            </div>
        </div>
        <Messiness recipe={recipe} onEdit={onEdit} />
        <div className="change-inputs">
            <h2>Inputs</h2>
            <div className="change-tiles">
                {ALL_FEATURES.map((feature) => {
                    const on = active.includes(feature.id);
                    const last = on && active.length === 1;
                    // aria-disabled, because a disabled button would drop keyboard focus.
                    return <button type="button" key={feature.id} className="change-tile" aria-label={`Input ${feature.label}`}
                        aria-pressed={on} aria-disabled={last || undefined}
                        title={last ? 'The network needs at least one input' : undefined}
                        onClick={() => { if (!last) onEdit((r) => toggleFeature(r, feature.id)); }}>
                        <span className="change-picture"><InputPicture feature={feature} extent={extent} /></span>
                        <span>{feature.label}</span>
                    </button>;
                })}
            </div>
        </div>
        <div className="change-layers">
            <h2>Layers</h2>
            <div className="change-stepper">
                <LayerStep change={-1} layers={layers} onEdit={onEdit} />
                <span aria-hidden="true">{layers}</span>
                <LayerStep change={1} layers={layers} onEdit={onEdit} />
            </div>
            <span className="sr-only" role="status">{layers} hidden layer{layers === 1 ? '' : 's'}</span>
        </div>
    </section>;
}

function LayerStep({ change, layers, onEdit }: { change: 1 | -1; layers: number; onEdit: EditNetwork }) {
    const atLimit = change > 0 ? layers >= MAX_HIDDEN_LAYERS : layers <= 0;
    // aria-disabled, because a disabled button would drop keyboard focus at the limit.
    return <button type="button" aria-disabled={atLimit || undefined}
        aria-label={change > 0 ? 'Add a hidden layer' : 'Remove the last hidden layer'}
        title={atLimit ? change > 0 ? `At most ${MAX_HIDDEN_LAYERS} hidden layers` : 'There is no hidden layer to remove' : undefined}
        onClick={() => { if (!atLimit) onEdit((r) => stepHiddenLayerCount(r, change)); }}>
        <span aria-hidden="true">{change > 0 ? '+' : '−'}</span>
    </button>;
}

function Messiness({ recipe, onEdit }: { recipe: ReadonlyExperimentRecipeV2; onEdit: EditNetwork }) {
    const input = useRef<HTMLInputElement>(null);
    // A dragged value holds only until the recipe changes, from this slider or elsewhere.
    const [draft, setDraft] = useState<{ value: number; recipe: ReadonlyExperimentRecipeV2 } | null>(null);
    const noise = recipe.data.noise;
    const value = draft?.recipe === recipe ? draft.value : noise;
    // React's onChange fires for every pixel of a drag; the native event fires on release and on each key step.
    useEffect(() => {
        const slider = input.current;
        if (!slider) return;
        const commit = () => {
            const next = Number(slider.value);
            onEdit((r) => setNoise(r, next), { merge: 'noise' });
        };
        slider.addEventListener('change', commit);
        return () => slider.removeEventListener('change', commit);
    }, [onEdit]);
    return <div className="change-messiness">
        <h2><label htmlFor="change-noise">Messiness</label></h2>
        <div>
            <input ref={input} id="change-noise" type="range" min={0} max={Math.max(50, noise)} step={5} value={value}
                aria-valuetext={`${value}%`} onBlur={() => setDraft(null)}
                onChange={(event) => setDraft({ value: Number(event.target.value), recipe })} />
            <span aria-hidden="true">{value}%</span>
        </div>
    </div>;
}
