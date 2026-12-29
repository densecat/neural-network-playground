import { useEffect, useState, type ReactNode } from 'react';
import type { ExperimentRunRecordV2 } from '@nn-playground/shared';
import type { RecipeDraftController } from '../../hooks/useRecipeDraft.ts';
import type { SaveCurrentRunController } from '../../hooks/useSaveCurrentRun.ts';
import type { TrainingHook } from '../../hooks/useTraining.ts';
import type { LabSection } from '../../productShell/atelierTypes.ts';
import { useLayoutStore } from '../../store/useLayoutStore.ts';
import { CheckpointPanel } from '../atelier/CheckpointPanel.tsx';
import { SetupEditor } from '../atelier/setup/SetupEditor.tsx';
import { Icon, TabPanels, Tabs } from '../atelier/ui.tsx';
import { lazyView, OptionalView } from '../common/lazyView.tsx';
import { CurrentRunCard } from '../controls/CurrentRunCard.tsx';
import { ExactNumbers } from './ExactNumbers.tsx';
import { NetworkView } from './NetworkView.tsx';

const TrainingExplanationPanel = lazyView(() => import('../EducationContent.ts').then((module) => module.TrainingExplanationPanel));
const RunHistoryPanel = lazyView(() => import('../WorkspaceUtilities.ts').then((module) => module.RunHistoryPanel));
const ConfigPanel = lazyView(() => import('../WorkspaceUtilities.ts').then((module) => module.ConfigPanel));
const CodeExportPanel = lazyView(() => import('../controls/CodeExportPanel.tsx').then((module) => module.CodeExportPanel));
const InspectionPanel = lazyView(() => import('../controls/InspectionPanel.tsx').then((module) => module.InspectionPanel));
const LossChart = lazyView(() => import('../ResultsContent.ts').then((module) => module.LossChart));
const ConfusionMatrix = lazyView(() => import('../ResultsContent.ts').then((module) => module.ConfusionMatrix));

const SECTIONS: readonly { id: LabSection; label: string }[] = [
    { id: 'setup', label: 'Setup' }, { id: 'numbers', label: 'Numbers' }, { id: 'hood', label: 'Under the hood' },
    { id: 'saved', label: 'Saved' }, { id: 'code', label: 'Code' },
];

interface LabProps {
    section: LabSection | null;
    prediction: ReactNode;
    draft: RecipeDraftController;
    training: TrainingHook;
    saveController: SaveCurrentRunController;
    regression: boolean;
    onSection(section: LabSection): void;
    onClose(): void;
    onTryVariation(record: ExperimentRunRecordV2): void;
}

export function Lab({ section, prediction, draft, training, saveController, regression, onSection, onClose, onTryVariation }: LabProps) {
    const setupTab = useLayoutStore((state) => state.setupTab);
    const setupRequest = useLayoutStore((state) => state.setupRequest);
    // Once visited, saved runs stay mounted: a typed name and a chosen comparison survive looking elsewhere.
    const [savedVisited, setSavedVisited] = useState(section === 'saved');
    useEffect(() => { if (section === 'saved') setSavedVisited(true); }, [section]);
    return <aside id="lab" className="lab" aria-label="Lab" hidden={section === null}>
        <div className="lab-head">
            <Tabs panelPrefix="lab" label="Lab sections" items={SECTIONS} value={section ?? 'setup'} onChange={onSection} />
            <button type="button" className="atelier-icon-button" aria-label="Close Lab" onClick={onClose}><Icon name="close" /></button>
        </div>
        {section !== null && <TabPanels panelPrefix="lab" items={SECTIONS} value={section} className="lab-section">
            {section === 'setup' && <SetupEditor controller={draft} part={setupTab} request={setupRequest} />}
            {section === 'numbers' && <>
                <ExactNumbers />
                <h2 id="lab-loss" tabIndex={-1}>Learning progress</h2>
                <OptionalView title="Learning chart unavailable"><LossChart /></OptionalView>
                <h2 id="lab-boundary" tabIndex={-1}>Prediction</h2>
                {prediction}
                {!regression && <>
                    <h2 id="lab-confusion" tabIndex={-1}>Errors & confusion</h2>
                    <OptionalView title="Confusion matrix unavailable"><ConfusionMatrix /></OptionalView>
                </>}
                <CurrentRunCard />
                {/* Last, because it comes and goes while training and must not move anything. */}
                <OptionalView title="Training explanation unavailable"><TrainingExplanationPanel /></OptionalView>
            </>}
            {section === 'hood' && <>
                <NetworkView />
                <OptionalView title="Workspace unavailable"><InspectionPanel onPause={training.pause} /></OptionalView>
            </>}
            {section === 'saved' && <>
                <h2>Session checkpoints</h2>
                <OptionalView title="Checkpoints unavailable"><CheckpointPanel training={training} /></OptionalView>
                <h2>Saved runs</h2>
            </>}
            {section === 'code' && <>
                <OptionalView title="Export view unavailable"><ConfigPanel onReset={training.reset} /></OptionalView>
                <OptionalView title="Export view unavailable"><CodeExportPanel /></OptionalView>
            </>}
        </TabPanels>}
        {(savedVisited || section === 'saved') && <div className="lab-section" hidden={section !== 'saved'}>
            <OptionalView title="Saved runs unavailable"><RunHistoryPanel saveController={saveController} onTryVariation={onTryVariation} variationDisabled={draft.busy} /></OptionalView>
        </div>}
    </aside>;
}
