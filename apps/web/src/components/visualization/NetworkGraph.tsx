import { memo } from 'react';
import { NetworkGraphCanvas } from './NetworkGraphCanvas.tsx';
import type { NetworkSelectionController } from './useNetworkSelectionController.ts';

export interface NetworkGraphProps { readonly selectionController?: NetworkSelectionController }

export const NetworkGraph = memo(function NetworkGraph({ selectionController }: NetworkGraphProps) {
    return <NetworkGraphCanvas controller={selectionController} />;
});
