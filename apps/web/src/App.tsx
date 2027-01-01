// App owns model lifetime, recipe drafts and visualization demand across navigation.
import { memo, useEffect, useLayoutEffect, useRef, useCallback, useState } from 'react';
import { DEFAULT_DEMAND, type ExperimentRunRecordV2 } from '@nn-playground/shared';
import { useLayoutStore } from './store/useLayoutStore.ts';
import { useTrainingStore } from './store/useTrainingStore.ts';
import { selectCheckpointBranchComplete } from './store/evidenceSelectors.ts';
import { usePlaygroundStore } from './store/usePlaygroundStore.ts';
import { useEditHistory, type EditNetwork } from './store/editHistory.ts';
import { useThemeEffect } from './store/theme.ts';
import { useSaveCurrentRun } from './hooks/useSaveCurrentRun.ts';
import { useTraining } from './hooks/useTraining.ts';
import { useAtelierViewport } from './hooks/useAtelierViewport.ts';
import { useRecipeDraft } from './hooks/useRecipeDraft.ts';
import { useExperimentMemoryStorageSync } from './hooks/useExperimentMemoryStorageSync.ts';
import { useNetworkSelectionModel, useNetworkSelectionState, type NetworkSelectionState } from './components/visualization/useNetworkSelectionController.ts';
import { useDecisionBoundaryController, useDecisionOverlayPreference, type DecisionOverlayPreference } from './components/visualization/useDecisionBoundaryController.ts';
import { AtelierHeader } from './components/atelier/AtelierHeader.tsx';
import { Dialog } from './components/atelier/ui.tsx';
import { lazyView, OptionalView } from './components/common/lazyView.tsx';
import { Lab } from './components/lab/Lab.tsx';
import { Play, type PlayProps } from './components/play/Play.tsx';
import { DatasetPlotStatus, Prediction, selectDatasetPlotStatus } from './components/play/Prediction.tsx';
import { PlayBar, getTrainingUnavailableReason } from './components/play/PlayBar.tsx';
import { LearningStatus } from './components/play/LearningStatus.tsx';
import { ChangeActions } from './components/play/ChangeActions.tsx';
import { DATASET_QUESTIONS } from './components/play/describeLearning.ts';
import { AccessibilityAnnouncer } from './components/layout/AccessibilityAnnouncer.tsx';
import { CompatibilityState } from './components/common/CompatibilityState.tsx';
import { ErrorBoundary } from './components/common/ErrorBoundary.tsx';
import type { LessonTarget } from './lessons/lessonRegistry.ts';
import type { LabSection } from './productShell/atelierTypes.ts';
import { HISTORY_SHORTCUTS, resolveHistoryShortcut, resolveTrainingShortcut, TRAINING_SHORTCUTS } from './shortcuts/trainingShortcuts.ts';

const ConceptLibrary = lazyView(() => import('./components/EducationContent.ts').then((module) => module.ConceptLibrary));
const GuidedLessonPanel = lazyView(() => import('./components/EducationContent.ts').then((module) => module.GuidedLessonPanel));

export default function App() {
    useThemeEffect();
    useExperimentMemoryStorageSync();
    const access = usePlaygroundStore((state) => state.access);
    const startFresh = usePlaygroundStore((state) => state.startFresh);
    useEffect(() => {
        const loadLocation = () => { void usePlaygroundStore.getState().loadFromUrl(); };
        window.addEventListener('hashchange', loadLocation);
        return () => window.removeEventListener('hashchange', loadLocation);
    }, []);
    const recoverWithDefault = useCallback(async () => {
        const result = await startFresh();
        if (!result.ok) throw new Error(result.issues.map((issue) => issue.message).join(' '));
    }, [startFresh]);
    if (access.status === 'incompatible') return <CompatibilityState access={access} onStartFresh={recoverWithDefault} />;
    return <AtelierShell />;
}

function AtelierShell() {
    const viewport = useAtelierViewport();
    const training = useTraining();
    const draft = useRecipeDraft();
    const saveController = useSaveCurrentRun(draft.appliedVariation);
    const overlay = useDecisionOverlayPreference();
    const selection = useNetworkSelectionState();
    const destination = useLayoutStore((s) => s.destination);
    const labSection = useLayoutStore((s) => s.lab);
    const inspectTab = useLayoutStore((s) => s.inspectTab);
    const activeLessonId = useLayoutStore((s) => s.activeLessonId);
    const configError = useTrainingStore((s) => s.configError);
    const workerError = useTrainingStore((s) => s.workerError);
    const task = usePlaygroundStore((s) => s.access.status === 'ready' ? s.access.prepared.document.recipe.task : null);
    const urlSyncNotice = usePlaygroundStore((s) => s.urlSyncNotice);
    const [helpOpen, setHelpOpen] = useState(false);
    const [changing, setChanging] = useState(false);
    const [pendingNavigation, setPendingNavigation] = useState<(() => void) | null>(null);
    const [lessonsVisited, setLessonsVisited] = useState(destination === 'lessons' || activeLessonId !== null);
    const [lessonHighlight, setLessonHighlight] = useState<LessonTarget | null>(null);
    const backgroundRef = useRef<HTMLDivElement>(null);
    const draftRef = useRef(draft);
    draftRef.current = draft;
    const trainingRef = useRef(training);
    useEffect(() => { trainingRef.current = training; }, [training]);
    const stableReset = useCallback(() => trainingRef.current.reset(), []);
    const requestGuardedNavigation = useCallback((action: () => void) => {
        if (draftRef.current.dirty) { setHelpOpen(false); setPendingNavigation(() => action); }
        else action();
    }, []);
    const onPlayground = destination === 'playground';
    const lab = onPlayground ? labSection : null;
    // The setup form must not go away with edits in it.
    const leaveSetup = (action: () => void) => { if (lab === 'setup') requestGuardedNavigation(action); else action(); };
    const openLab = (section: LabSection) => { if (section !== lab) leaveSetup(() => useLayoutStore.getState().openLab(section)); };
    const closeLab = () => leaveSetup(() => useLayoutStore.getState().closeLab());
    const tryVariation = useCallback((record: ExperimentRunRecordV2) => {
        requestGuardedNavigation(() => {
            if (draftRef.current.commands.variation(record)) useLayoutStore.getState().openSetup('training');
        });
    }, [requestGuardedNavigation]);
    // Unapplied setup changes are settled first, so neither they nor this edit gets lost.
    const changeNetwork = useCallback((change: () => void) => {
        requestGuardedNavigation(() => {
            // An untouched draft can still hold the recipe from before this change.
            draftRef.current.commands.cancel();
            change();
        });
    }, [requestGuardedNavigation]);
    const editNetwork = useCallback<EditNetwork>((edit, options) => changeNetwork(() => useEditHistory.getState().editNetwork(edit, options)), [changeNetwork]);
    const undo = useCallback(() => changeNetwork(() => useEditHistory.getState().undo()), [changeNetwork]);
    const redo = useCallback(() => changeNetwork(() => useEditHistory.getState().redo()), [changeNetwork]);
    // The panel and a neuron's details take turns.
    const { selectedNode, commands: selectionCommands } = selection;
    const onChanging = useCallback((open: boolean) => {
        if (open) selectionCommands.clearSelection();
        setChanging(open);
    }, [selectionCommands]);
    useEffect(() => { if (selectedNode) setChanging(false); }, [selectedNode]);
    useEffect(() => { if (destination === 'lessons') setLessonsVisited(true); }, [destination]);

    // The Lab opens beside the network where both fit, and in its place where they do not.
    const labAlone = lab !== null && (viewport.width < 1200 || activeLessonId !== null);
    const showPlay = onPlayground && !labAlone;
    const layout = viewport.compact ? 'compact' : viewport.width < 1200 || lab !== null || activeLessonId !== null ? 'stacked' : 'wide';
    // On narrow screens the lesson panel leads the workspace in the DOM, not just
    // visually. It is keyed, so reordering never remounts it and loses the lesson.
    const lessonFirst = viewport.width <= 900;
    const lessonAbove = lessonFirst && activeLessonId !== null && onPlayground;
    const lessonHostRef = useRef<HTMLDivElement>(null);
    // Moving DOM nodes can drop focus, so restore it after a resize reorders them.
    const lessonOrder = useRef(lessonFirst);
    const reorderFocus = useRef<Element | null>(null);
    if (lessonOrder.current !== lessonFirst) {
        lessonOrder.current = lessonFirst;
        reorderFocus.current = document.activeElement;
    }
    useLayoutEffect(() => {
        const focused = reorderFocus.current;
        reorderFocus.current = null;
        if (focused instanceof HTMLElement && focused !== document.activeElement) focused.focus({ preventScroll: true });
    }, [lessonFirst]);
    // Starting or resuming a lesson from further down the page brings its step into view.
    useEffect(() => {
        const host = lessonHostRef.current;
        if (!host || !activeLessonId || destination !== 'playground') return;
        if (lessonAbove) host.scrollIntoView?.({ block: 'nearest' });
        // Beside the workspace the panel is tall, so only its top edge matters.
        else if (viewport.width >= 1200 && host.getBoundingClientRect().top < 0) host.scrollIntoView?.({ block: 'start' });
    }, [activeLessonId, destination]); // eslint-disable-line react-hooks/exhaustive-deps -- resizing must not scroll

    // Only mounted evidence demands expensive worker projections. This is the sole writer.
    const regression = task?.kind === 'regression';
    useEffect(() => {
        const next = { ...DEFAULT_DEMAND,
            needDecisionBoundary: showPlay || lab === 'numbers',
            needNeuronGrids: showPlay,
            needLayerStats: lab === 'hood',
            needActivationHistograms: lab === 'hood' && inspectTab === 'activations',
            needConfusionMatrix: lab === 'numbers' && !regression,
        };
        const store = usePlaygroundStore.getState();
        if (Object.entries(next).some(([key,value]) => store.demand[key as keyof typeof next] !== value)) store.setDemand(next);
    }, [showPlay,lab,inspectTab,regression]);

    useEffect(() => {
        const handler = (event: KeyboardEvent) => {
            if (workerError || event.isComposing || document.querySelector('dialog[open], [role="menu"]')) return;
            const history = onPlayground ? resolveHistoryShortcut(event) : null;
            if (history) {
                const { past, future } = useEditHistory.getState();
                if ((history === 'undo' ? past : future).length === 0) return;
                event.preventDefault();
                (history === 'undo' ? undo : redo)();
                return;
            }
            const action = resolveTrainingShortcut(event);
            if (!action) return;
            const current = useTrainingStore.getState();
            const preparing = usePlaygroundStore.getState().preparation.status === 'preparing';
            const pausing = action === 'play-pause' && current.status === 'running';
            if (!pausing && (getTrainingUnavailableReason(current, preparing) || (action !== 'reset' && selectCheckpointBranchComplete(current)))) return;
            event.preventDefault();
            if (action === 'play-pause') { if (current.status === 'running') trainingRef.current.pause(); else trainingRef.current.play(); }
            else if (action === 'step') { if (current.status !== 'running') trainingRef.current.step(); }
            else trainingRef.current.reset();
        };
        window.addEventListener('keydown',handler);
        return () => window.removeEventListener('keydown',handler);
    }, [workerError, onPlayground, undo, redo]);

    useEffect(() => {
        if (pendingNavigation && !draft.dirty && !draft.submitted && !draft.error) {
            const action = pendingNavigation; setPendingNavigation(null); action();
        }
    }, [pendingNavigation, draft.dirty, draft.submitted, draft.error]);

    const workspace = <div key="workspace" className="atelier-workspace" hidden={!onPlayground}>
        {showPlay && <ErrorBoundary title="Workspace unavailable" description="This view could not render. Your experiment remains available in the Lab.">
            <PlayWorkspace layout={layout} overlay={overlay} selection={selection} onEdit={editNetwork} changing={changing} onChanging={onChanging} />
        </ErrorBoundary>}
        <Lab section={lab} prediction={<LivePrediction overlay={overlay} picture={labAlone} details />} draft={draft} training={training} saveController={saveController}
            regression={regression} onSection={openLab} onClose={() => leaveSetup(() => { useLayoutStore.getState().closeLab(); document.querySelector<HTMLElement>('[aria-controls="lab"]')?.focus(); })} onTryVariation={tryVariation} />
    </div>;
    const lessonHost = (lessonsVisited || !onPlayground) && <div key="lesson" ref={lessonHostRef} className={lessonAbove ? 'atelier-lesson-host atelier-lesson-host--above' : 'atelier-lesson-host'} hidden={onPlayground && !activeLessonId}><OptionalView title="Lessons unavailable"><GuidedLessonPanel onNavigate={requestGuardedNavigation} onReset={stableReset} onHighlightChange={setLessonHighlight} /></OptionalView></div>;
    return <div className="atelier" data-destination={destination} data-lab={lab ?? undefined} data-short-viewport={viewport.short || undefined} data-bar={viewport.width < 360 ? 'tiny' : viewport.compact ? 'phone' : viewport.width < 900 ? 'tablet' : undefined} ref={backgroundRef} data-lesson-highlight={lessonHighlight ?? undefined}>
        <a className="skip-link" href="#main-content" onClick={(event) => { event.preventDefault(); document.getElementById('main-content')?.focus(); }}>Skip to main content</a>
        <TrainingAnnouncements />
        <AtelierHeader destination={destination} labOpen={lab !== null}
            onPlay={closeLab}
            onLab={() => { if (lab === null) openLab('setup'); else closeLab(); }}
            onShare={() => openLab('code')}
            onLessons={() => leaveSetup(() => useLayoutStore.getState().navigate('lessons'))}
            onHelp={() => setHelpOpen(true)} />
        <main data-guided={activeLessonId && onPlayground ? 'true' : undefined} id="main-content" tabIndex={-1} className="atelier-main" aria-label="Neural network playground workspace">
            <div className="atelier-heading">{onPlayground
                ? <><h1 className={labAlone ? 'sr-only' : undefined}>{task ? DATASET_QUESTIONS[task.dataset] : 'Experiment'}</h1>{!labAlone && <LearningStatus />}{showPlay && <ChangeActions changing={changing} onChanging={onChanging} onUndo={undo} onRedo={redo} />}</>
                : <><h1>Learn by experimenting</h1><p>Small experiments. Ideas that become visible.</p></>}</div>
            {onPlayground && urlSyncNotice && <div className="atelier-notice"><p role="status">{urlSyncNotice}</p><button type="button" onClick={() => usePlaygroundStore.getState().syncToUrl()}>Retry address update</button></div>}
            {configError && <div className="atelier-notice" role="alert"><p>{configError}</p><button type="button" onClick={() => useTrainingStore.getState().retryConfigSync()}>Retry configuration</button></div>}
            <div className="atelier-workspace-layout">
                {lessonFirst ? [lessonHost, workspace] : [workspace, lessonHost]}
            </div>
        </main>
        <PlayBar training={training} />
        {!workerError && !pendingNavigation && helpOpen && <Dialog title="Shortcuts & help" onClose={() => setHelpOpen(false)}>
            <div className="atelier-help"><p>Press play and watch the network learn. + and − above a layer change its neurons; Change opens the dots, inputs and layers. The network then starts over. Open the Lab to change how it learns and to see exact numbers. Training continues when you change views.</p><dl>{[...TRAINING_SHORTCUTS, ...HISTORY_SHORTCUTS].map((shortcut) => <div key={shortcut.label}><dt><kbd>{shortcut.label}</kbd></dt><dd>{shortcut.description}</dd></div>)}</dl><p>Shortcuts are inactive while editing fields or using a menu or dialog. Step is available while paused.</p><p>Saved runs hold evaluated evidence. Applying a saved recipe starts a fresh model; session checkpoints restore parameters and optimizer state. Eligible checkpoints can branch into a new run with seeded replay.</p><OptionalView title="Concept library unavailable"><ConceptLibrary /></OptionalView></div>
        </Dialog>}
        {!workerError && pendingNavigation && <Dialog title="Apply your setup changes?" onClose={() => { if (!draft.busy) setPendingNavigation(null); }} alert>
            <p>Your setup has changes that are not applied yet. Apply them first, discard them, or stay to keep editing.</p>
            {draft.error && <div role="alert" className="atelier-error"><p>{draft.error}</p>{draft.submitted && <button type="button" onClick={draft.commands.retry}>Retry configuration</button>}</div>}
            <div className="atelier-dialog-actions"><button type="button" disabled={draft.busy || draft.submitted} onClick={() => setPendingNavigation(null)}>Stay</button><button type="button" disabled={draft.busy || draft.submitted} onClick={() => { draft.commands.cancel(); const action = pendingNavigation; setPendingNavigation(null); action(); }}>Discard changes</button><button type="button" className="atelier-primary" disabled={!draft.canApply} onClick={() => { void draft.commands.apply(); }}>Apply changes</button></div>
        </Dialog>}
        {workerError && <Dialog title="Worker connection lost" persistent backgroundRef={backgroundRef} description={`${workerError} Refresh the page to restart the playground.`} onClose={() => { /* Persistent recovery requires reload. */ }} alert><p>{workerError}</p><p>Refresh the page to restart the playground.</p><button type="button" className="atelier-primary" onClick={() => window.location.reload()}>Refresh page</button></Dialog>}
    </div>;
}

// Controller state stays with the shell while frame subscriptions follow the evidence views.
function PlayWorkspace({ layout, selection, overlay, onEdit, changing, onChanging }: Pick<PlayProps, 'layout' | 'onEdit' | 'changing' | 'onChanging'> & { selection: NetworkSelectionState; overlay: DecisionOverlayPreference }) {
    const graph = useNetworkSelectionModel(selection, true);
    return <Play layout={layout} graph={graph} onEdit={onEdit} changing={changing} onChanging={onChanging} prediction={<LivePrediction overlay={overlay} />} />;
}

const LivePrediction = memo(function LivePrediction(props: { overlay: DecisionOverlayPreference; picture?: boolean; details?: boolean }) {
    const status = useTrainingStore(selectDatasetPlotStatus);
    if (status !== 'ready') return <DatasetPlotStatus className="decision-boundary" status={status} />;
    return <ReadyPrediction {...props} />;
});

function ReadyPrediction({ overlay, picture, details }: { overlay: DecisionOverlayPreference; picture?: boolean; details?: boolean }) {
    return <Prediction controller={useDecisionBoundaryController(overlay)} picture={picture} details={details} />;
}

function TrainingAnnouncements() {
    const status = useTrainingStore((s) => s.status);
    const pauseReason = useTrainingStore((s) => s.pauseReason);
    const pendingConfigSource = useTrainingStore((s) => s.pendingConfigSource);
    const configError = useTrainingStore((s) => s.configError);
    const configErrorSource = useTrainingStore((s) => s.configErrorSource);
    const workerError = useTrainingStore((s) => s.workerError);
    const evidenceGenerationId = useTrainingStore((s) => s.evidenceGenerationId);
    const trainedRecipe = useTrainingStore((s) => s.trainedRecipe);
    const trainedRecipeSource = useTrainingStore((s) => s.trainedRecipeSource);
    return <AccessibilityAnnouncer
        status={status}
        pauseReason={pauseReason}
        workerError={workerError}
        pendingConfigSource={pendingConfigSource}
        configError={configError}
        configErrorSource={configErrorSource}
        evidenceGenerationId={evidenceGenerationId}
        trainedRecipe={trainedRecipe}
        trainedRecipeSource={trainedRecipeSource}
    />;
}
