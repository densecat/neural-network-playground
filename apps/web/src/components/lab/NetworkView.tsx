import { useLayoutStore } from '../../store/useLayoutStore.ts';
import { edgeFilterOptions } from '../visualization/networkGraphPainter.ts';

/** Options for the network drawing on Play. */
export function NetworkView() {
    const view = useLayoutStore((state) => state.graphView);
    const filter = useLayoutStore((state) => state.edgeFilter);
    const { setGraphView, setEdgeFilter } = useLayoutStore.getState();
    return <section className="network-view" aria-labelledby="network-view-title">
        <h2 id="network-view-title">Network drawing</h2>
        <p>Orange lines are positive weights and blue lines are negative. Wider means a larger absolute weight. Paths of a selected neuron are dashed when negative. In Activations, a dotted ring marks a neuron that is almost always near zero or saturated.</p>
        <div className="toggle-group" role="group" aria-label="Topology view mode">{(['weights', 'activations'] as const).map((mode) => <button key={mode} type="button" aria-pressed={view === mode} onClick={() => setGraphView(mode)}>{mode === 'weights' ? 'Weights' : 'Activations'}</button>)}</div>
        <div className="toggle-group" role="group" aria-label="Edge filter">{edgeFilterOptions.map((option) => <button key={option.id} type="button"
            aria-label={option.id === 'strong' ? 'Show only strong edges' : `Show ${option.label.toLowerCase()} edges`}
            aria-pressed={filter === option.id} onClick={() => setEdgeFilter(option.id)}>{option.label}</button>)}</div>
    </section>;
}
