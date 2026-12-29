import { useState } from 'react';
import { MAX_NEURONS_PER_LAYER } from '@nn-playground/shared';

export type StepLayerWidth = (layerIndex: number, change: 1 | -1) => void;
/** Room for the label between the buttons, for the bare count over them, or for neither. */
export type LayerSizeFit = 'label' | 'count' | 'stacked';

interface LayerSizeControlsProps {
    /** Hidden layers from the input side: neurons, and the layer's place in the graph. */
    layers: readonly { readonly width: number; readonly x: number }[];
    fit: LayerSizeFit;
    onStep: StepLayerWidth;
    /** Keyboard focus reached a button; the graph may have to pan to show it. */
    onReveal(layerIndex: number): void;
}

/** + and − above each hidden layer. They stay put while neurons come and go below them. */
export function LayerSizeControls({ layers, fit, onStep, onReveal }: LayerSizeControlsProps) {
    const [edited, setEdited] = useState<number | null>(null);
    const width = edited === null ? undefined : layers[edited]?.width;
    return <div className="layer-sizes">
        {layers.map((layer, index) => <div key={index} role="group" aria-label={`Hidden layer ${index + 1}: ${layer.width} neuron${layer.width === 1 ? '' : 's'}`}
            className="layer-size" data-fit={fit} style={{ left: layer.x }}>
            {([-1, 1] as const).map((change) => {
                const atLimit = change > 0 ? layer.width >= MAX_NEURONS_PER_LAYER : layer.width <= 1;
                // aria-disabled, because a disabled button would drop keyboard focus at the limit.
                return <button key={change} type="button" aria-disabled={atLimit || undefined}
                    aria-label={change > 0 ? `Add a neuron to hidden layer ${index + 1}` : `Remove a neuron from hidden layer ${index + 1}`}
                    title={atLimit
                        ? change > 0 ? `A layer holds at most ${MAX_NEURONS_PER_LAYER} neurons` : 'A layer needs at least one neuron'
                        : `${change > 0 ? 'Add' : 'Remove'} a neuron. The network starts over.`}
                    onFocus={() => onReveal(index)}
                    onClick={() => { if (!atLimit) { setEdited(index); onStep(index, change); } }}>
                    <span aria-hidden="true">{change > 0 ? '+' : '−'}</span>
                </button>;
            })}
        </div>)}
        <span className="sr-only" role="status" aria-label="Layer size">
            {width !== undefined && `Hidden layer ${edited! + 1} has ${width} neuron${width === 1 ? '' : 's'}`}
        </span>
    </div>;
}
