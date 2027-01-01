import { memo } from 'react';
import { NetworkGraphCanvas } from './NetworkGraphCanvas.tsx';
import type { StepLayerWidth } from './LayerSizeControls.tsx';
import type { NetworkSelectionController } from './useNetworkSelectionController.ts';

export interface NetworkGraphProps { readonly selectionController?: NetworkSelectionController; readonly onStepWidth?: StepLayerWidth }

export const NetworkGraph = memo(function NetworkGraph({ selectionController, onStepWidth }: NetworkGraphProps) {
    return <NetworkGraphCanvas controller={selectionController} onStepWidth={onStepWidth} />;
});
