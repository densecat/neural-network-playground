import { memo, useEffect, useMemo, useRef, type CSSProperties, type ReactNode } from 'react';
import { getDatasetContract } from '@nn-playground/engine';
import { usePlaygroundStore } from '../../store/usePlaygroundStore.ts';
import { useTrainingStore } from '../../store/useTrainingStore.ts';
import { useThemeStore, readPlotPalette } from '../../store/theme.ts';
import { NetworkGraph } from '../visualization/NetworkGraph.tsx';
import { NetworkSelectionDeck } from '../visualization/NetworkSelectionDeck.tsx';
import type { StepLayerWidth } from '../visualization/LayerSizeControls.tsx';
import type { NetworkSelectionController } from '../visualization/useNetworkSelectionController.ts';
import { CLASS_COLORS, CLASS_NAMES, fieldColor, hexRgb } from '../visualization/plotColors.ts';
import { usePlotExtent } from '../visualization/plotView.ts';
import { DatasetPlotStatus, selectDatasetPlotStatus } from './Prediction.tsx';

const DataPlot = memo(function DataPlot() {
    const status = useTrainingStore(selectDatasetPlotStatus);
    const points = useTrainingStore((s) => s.trainPoints);
    const task = usePlaygroundStore((s) => s.access.status === 'ready' ? s.access.prepared.document.recipe.task : null);
    const noise = usePlaygroundStore((s) => s.access.status === 'ready' ? s.access.prepared.document.recipe.data.noise : 0);
    const theme = useThemeStore((s) => s.resolved);
    const background = useMemo(() => { void theme; return hexRgb(readPlotPalette().background); }, [theme]);
    const extent = usePlotExtent();
    const regression = task?.kind === 'regression';
    const range = useMemo(() => {
        const domain = task && getDatasetContract(task.dataset).targetDomain;
        return domain?.kind === 'continuous' ? domain.boundsForNoise(noise) : [0,1];
    }, [task,noise]);
    if (status !== 'ready') return <DatasetPlotStatus className="atelier-data-plot" status={status} />;
    return <svg className="atelier-data-plot" viewBox="0 0 256 256" role="img" aria-label={`${points.length} training samples plotted by x and y; ${regression ? 'color shows continuous target' : 'color shows target class'}`}>
        {points.map((point, index) => <circle key={index} cx={(point.x/extent+1)*128} cy={(1-point.y/extent)*128} r={3.2} fill={regression ? `rgb(${fieldColor((point.label-range[0])/(range[1]-range[0] || 1),background).join(',')})` : CLASS_COLORS[point.label] ?? CLASS_COLORS[0]} stroke="var(--bg-primary)" strokeWidth=".5" />)}
    </svg>;
});

function Legend() {
    const task = usePlaygroundStore((s) => s.access.status === 'ready' ? s.access.prepared.document.recipe.task : null);
    const noise = usePlaygroundStore((s) => s.access.status === 'ready' ? s.access.prepared.document.recipe.data.noise : 0);
    const domain = task && getDatasetContract(task.dataset).targetDomain;
    const names = domain?.kind === 'continuous' ? domain.boundsForNoise(noise).map((bound) => bound.toFixed(2)) : CLASS_NAMES.slice(0, task?.kind === 'multiclass-classification' ? 3 : 2);
    return <div className="atelier-class-legend">{names.map((name, index) => <span key={index}><i style={{ '--class-color': CLASS_COLORS[index] } as CSSProperties} />{name}</span>)}</div>;
}

export interface PlayProps {
    /** Only `wide` has room for the dots on their own; the belief picture shows the same ones. */
    layout: 'compact' | 'stacked' | 'wide';
    prediction: ReactNode;
    graph: NetworkSelectionController;
    onStepWidth: StepLayerWidth;
}

export function Play({ layout, prediction, graph, onStepWidth }: PlayProps) {
    const selected = graph.model.kind === 'selected';
    const detail = useRef<HTMLElement>(null);
    // Below the pictures, the details would otherwise open out of sight.
    useEffect(() => { if (selected && layout !== 'wide') detail.current?.scrollIntoView?.({ block: 'nearest' }); }, [selected, layout]);
    const network = <section key="network" className="atelier-network-model" aria-label="Network"><NetworkGraph selectionController={graph} onStepWidth={onStepWidth} /></section>;
    const belief = <section key="belief" className="atelier-network-prediction"><div className="play-title"><h2>What it believes</h2>{layout !== 'wide' && <Legend />}</div>{prediction}</section>;
    const side = selected
        ? <section key="side" ref={detail} className="atelier-neuron-detail"><NetworkSelectionDeck model={graph.model} onClear={graph.commands.clearSelection} /></section>
        : layout === 'wide' && <section key="side" className="atelier-network-data"><h2>The dots</h2><DataPlot /><Legend /></section>;
    return <div className="atelier-network" data-layout={layout}>
        {layout === 'wide' ? [side, network, belief] : layout === 'stacked' ? [network, belief, side] : [belief, network, side]}
    </div>;
}
