import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import {
    DEFAULT_EXPERIMENT_DOCUMENT,
    PREPARED_PRESETS,
    type LiveTrainingSignal,
    type PreparedExperimentDocumentV2,
    type SchemaResult,
} from '@nn-playground/shared';
import {
    getLessonDefinition,
    getLessonRecipe,
    LESSON_DEFINITIONS,
} from '../../lessons/lessonRegistry.ts';
import {
    usePlaygroundStore,
    type PlaygroundStore,
} from '../../store/usePlaygroundStore.ts';
import { currentPreparedForTest } from '../../test/playgroundStoreTestUtils.ts';
import { setNoise } from '../../store/recipeEdits.ts';
import { useLayoutStore } from '../../store/useLayoutStore.ts';
import { useTrainingStore } from '../../store/useTrainingStore.ts';
import { createScientificTrustFixtures } from '../../test/scientificTrustFixtures.ts';
import { GuidedLessonPanel } from './GuidedLessonPanel.tsx';
import { STATE_EFFECTS } from '../../copy/stateEffects.ts';

type ApplyResult = SchemaResult<PreparedExperimentDocumentV2>;

function mockCompactLessonDrawer(matches: boolean) {
    Object.defineProperty(window, 'matchMedia', {
        writable: true,
        configurable: true,
        value: vi.fn().mockImplementation((query: string) => ({
            matches,
            media: query,
            onchange: null,
            addEventListener: vi.fn(),
            removeEventListener: vi.fn(),
            addListener: vi.fn(),
            removeListener: vi.fn(),
            dispatchEvent: vi.fn(),
        })),
    });
}

function resetLayout() {
    useLayoutStore.setState({
        destination: 'lessons', workspaceTab: 'setup', setupTab: 'dataset',

        audienceMode: 'explore',

        activeLessonId: null,
        activeLessonStepIndex: null,
        lessonCueDismissed: false,
        hasStartedLesson: false,
    });
}

function resetTrainingTransactionState() {
    useTrainingStore.setState({
        dataConfigLoading: false,
        networkConfigLoading: false,
        featuresConfigLoading: false,
        trainingConfigLoading: false,
        presetConfigLoading: false,
        pendingConfigSource: null,
        configError: null,
        configErrorSource: null,
        configSyncNonce: 0,
    });
}

function deferApplyCompletion(apply: PlaygroundStore['applyRecipe']) {
    let release!: () => void;
    let pending: Promise<ApplyResult> | null = null;
    const gate = new Promise<void>((resolve) => {
        release = resolve;
    });
    const applyRecipe = vi.fn((entry: Parameters<PlaygroundStore['applyRecipe']>[0]) => {
        pending = (async () => {
            const result = await apply(entry);
            await gate;
            return result;
        })();
        return pending;
    });

    return {
        applyRecipe,
        release,
        wait: async () => {
            if (!pending) throw new Error('Deferred apply was not started');
            return pending;
        },
    };
}

async function chooseXorLesson(user: ReturnType<typeof userEvent.setup>) {
    await user.selectOptions(
        screen.getByRole('combobox', { name: 'Guided lesson' }),
        'lesson-xor-hidden-layers',
    );
}

describe('GuidedLessonPanel', () => {
    let originalApplyRecipe: PlaygroundStore['applyRecipe'];
    let initialLiveSignal: LiveTrainingSignal;

    beforeAll(async () => {
        initialLiveSignal = (await createScientificTrustFixtures()).liveSignal;
    });

    beforeEach(async () => {
        mockCompactLessonDrawer(false);
        originalApplyRecipe = usePlaygroundStore.getState().applyRecipe;
        const restored = await usePlaygroundStore.getState().replaceDocument(DEFAULT_EXPERIMENT_DOCUMENT);
        expect(restored.ok).toBe(true);
        resetLayout();
        resetTrainingTransactionState();
        useTrainingStore.getState().resetEvidence();
    });

    afterEach(() => {
        act(() => {
            usePlaygroundStore.setState({ applyRecipe: originalApplyRecipe });
        });
        vi.restoreAllMocks();
    });

    it('awaits the exact XOR recipe before reset, step activation, layout, and highlight', async () => {
        const user = userEvent.setup();
        const onReset = vi.fn();
        const onHighlightChange = vi.fn();
        const target = getLessonRecipe(getLessonDefinition('lesson-xor-hidden-layers')!);

        render(<GuidedLessonPanel onReset={onReset} onHighlightChange={onHighlightChange} />);
        await chooseXorLesson(user);
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));

        await waitFor(() => {
            expect(currentPreparedForTest()?.identities.canonicalRecipeKey)
                .toBe(target.prepared.identities.canonicalRecipeKey);
        });
        expect(currentPreparedForTest()?.identities.recipeFingerprint)
            .toBe(target.prepared.identities.recipeFingerprint);
        expect(onReset).toHaveBeenCalledTimes(1);
        expect(onHighlightChange).toHaveBeenLastCalledWith('data');
        expect(useLayoutStore.getState()).toMatchObject({
            activeLessonId: 'lesson-xor-hidden-layers',
            activeLessonStepIndex: 0,
            workspaceTab: 'setup', setupTab: 'dataset',

        });
        expect(screen.getByText('Step 1 of 4')).toBeInTheDocument();
    });

    it('starts the single-neuron lesson when nothing else has been chosen', async () => {
        const user = userEvent.setup();
        render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />);

        expect(screen.getByRole('combobox', { name: 'Guided lesson' }))
            .toHaveValue('lesson-single-neuron-linear-separator');
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await screen.findByText('Step 1 of 3');

        expect(useLayoutStore.getState().activeLessonId).toBe('lesson-single-neuron-linear-separator');
    });

    it('discloses the reset consequence before starting without leaving a start control active', async () => {
        const user = userEvent.setup();
        const onReset = vi.fn();
        render(<GuidedLessonPanel onReset={onReset} onHighlightChange={vi.fn()} />);
        await chooseXorLesson(user);

        expect(screen.getByText(STATE_EFFECTS['lesson-start'], { exact: true })).toBeVisible();
        const startButton = screen.getByRole('button', { name: 'Start lesson and reset' });
        expect(startButton).toBeEnabled();
        expect(startButton).toHaveAccessibleDescription(STATE_EFFECTS['lesson-start']);

        await user.click(startButton);
        await screen.findByText('Step 1 of 4');

        expect(onReset).toHaveBeenCalledTimes(1);
        expect(screen.getByText(STATE_EFFECTS['lesson-start'], { exact: true }).closest('details')).not.toHaveAttribute('open');
        expect(screen.queryByRole('button', { name: 'Start lesson and reset' })).not.toBeInTheDocument();
    });

    it('owns a unique persistent non-live lesson-start description per panel', () => {
        render(
            <>
                <GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />
                <GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />
            </>,
        );

        const startButtons = screen.getAllByRole('button', { name: 'Start lesson and reset' });
        const descriptionIds = startButtons.map((button) => {
            expect(button).toHaveAccessibleDescription(STATE_EFFECTS['lesson-start']);
            const ids = (button.getAttribute('aria-describedby') ?? '')
                .split(/\s+/u)
                .filter(Boolean);
            expect(ids).toHaveLength(1);
            const description = document.getElementById(ids[0]);
            expect(description).toHaveTextContent(STATE_EFFECTS['lesson-start']);
            expect(description).toBeVisible();
            expect(description?.closest('[aria-live], [role="status"], [role="alert"]'))
                .toBeNull();
            return ids[0];
        });

        expect(new Set(descriptionIds).size).toBe(startButtons.length);
    });

    it('runs through lesson navigation and clears the highlight on finish', async () => {
        const user = userEvent.setup();
        const onHighlightChange = vi.fn();
        render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={onHighlightChange} />);
        await chooseXorLesson(user);

        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await screen.findByText('Step 1 of 4');

        await user.click(screen.getByRole('button', { name: 'Next lesson step' }));
        expect(onHighlightChange).toHaveBeenLastCalledWith('network');
        expect(useLayoutStore.getState()).toMatchObject({
            activeLessonStepIndex: 1,
            workspaceTab: 'setup', setupTab: 'network',

        });

        await user.click(screen.getByRole('button', { name: 'Next lesson step' }));
        expect(onHighlightChange).toHaveBeenLastCalledWith('hyperparams');
        expect(screen.getByText('Step 3 of 4')).toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: 'Next lesson step' }));
        expect(onHighlightChange).toHaveBeenLastCalledWith('transport');
        expect(useLayoutStore.getState()).toMatchObject({ workspaceTab: 'results', resultsTab: 'boundary' });

        await user.click(screen.getByRole('button', { name: 'Finish guided lesson' }));
        expect(onHighlightChange).toHaveBeenLastCalledWith(null);
        expect(useLayoutStore.getState()).toMatchObject({
            activeLessonId: null,
            activeLessonStepIndex: null,
        });
        expect(screen.getByRole('button', { name: 'Start lesson and reset' })).toBeInTheDocument();
    });

    it('opens Boundary for a boundary observation when Loss was persisted', async () => {
        const user = userEvent.setup();
        useLayoutStore.setState({

            resultsTab: 'learning',
        });
        render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />);
        await chooseXorLesson(user);

        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await screen.findByText('Step 1 of 4');
        await user.click(screen.getByRole('button', { name: 'Next lesson step' }));
        await user.click(screen.getByRole('button', { name: 'Next lesson step' }));
        await user.click(screen.getByRole('button', { name: 'Next lesson step' }));

        expect(useLayoutStore.getState()).toMatchObject({

            resultsTab: 'boundary',
        });
        expect(screen.getByText(
            'Select Step once, then watch the XOR decision boundary update in Results → Boundary.',
        )).toBeVisible();
        expect(screen.getByRole('button', { name: 'Previous' })).toBeEnabled();
    });

    it('opens Loss for a loss observation when Boundary was persisted', async () => {
        const user = userEvent.setup();
        useLayoutStore.setState({

            resultsTab: 'boundary',
        });
        render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />);

        await user.selectOptions(
            screen.getByRole('combobox', { name: 'Guided lesson' }),
            'lesson-learning-rate-tuning',
        );
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await screen.findByText('Step 1 of 4');
        await user.click(screen.getByRole('button', { name: 'Next lesson step' }));

        expect(useLayoutStore.getState()).toMatchObject({

            resultsTab: 'learning',
        });
        expect(screen.getByText(
            'Select Step once, then compare the new and previous points in Results → Learning.',
        )).toBeVisible();
        expect(screen.queryByText('Done')).not.toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Next lesson step' })).toBeEnabled();
    });

    it('returns an edit-reset-compare action to Build Hyperparameters and preselects Loss', async () => {
        const user = userEvent.setup();
        render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />);

        await user.selectOptions(
            screen.getByRole('combobox', { name: 'Guided lesson' }),
            'lesson-regularization-overfitting',
        );
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await screen.findByText('Step 1 of 4');
        await user.click(screen.getByRole('button', { name: 'Next lesson step' }));
        await user.click(screen.getByRole('button', { name: 'Next lesson step' }));
        act(() => useLayoutStore.getState().setResultsTab('boundary'));
        await user.click(screen.getByRole('button', { name: 'Next lesson step' }));

        expect(useLayoutStore.getState()).toMatchObject({

            workspaceTab: 'setup', setupTab: 'training',

            resultsTab: 'learning',
        });
        expect(screen.getByText(
            'Change Penalty, select Apply changes, open Results → Learning, run training, then compare the train/test gap in Results → Learning.',
        )).toBeVisible();
        expect(screen.queryByText('Done')).not.toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Previous' })).toBeEnabled();
    });

    it('shows a training-step action and Done transition without gating or advancing Next', async () => {
        const user = userEvent.setup();
        const staleSignal = {
            ...initialLiveSignal,
            model: {
                ...initialLiveSignal.model,
                revision: 8,
                step: 8,
            },
        };
        useTrainingStore.setState({ latestLiveSignal: staleSignal });
        render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />);

        await user.selectOptions(
            screen.getByRole('combobox', { name: 'Guided lesson' }),
            'lesson-learning-rate-tuning',
        );
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await screen.findByText('Step 1 of 4');
        await user.click(screen.getByRole('button', { name: 'Next lesson step' }));

        expect(screen.getByText('Try this')).toBeVisible();
        expect(screen.getByText(
            'Select Step once, then compare the new and previous points in Results → Learning.',
        )).toBeVisible();
        expect(screen.queryByText('Done')).not.toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Previous' })).toBeEnabled();
        expect(screen.getByRole('button', { name: 'Next lesson step' })).toBeEnabled();

        act(() => {
            useTrainingStore.setState({ latestLiveSignal: { ...staleSignal } });
        });
        expect(screen.queryByText('Done')).not.toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Next lesson step' })).toBeEnabled();

        act(() => {
            useTrainingStore.setState({
                latestLiveSignal: {
                    ...initialLiveSignal,
                    model: {
                        ...initialLiveSignal.model,
                        generationId: initialLiveSignal.model.generationId - 1,
                        revision: 100,
                        step: 100,
                    },
                },
            });
        });
        expect(screen.queryByText('Done')).not.toBeInTheDocument();

        act(() => {
            useTrainingStore.setState({
                latestLiveSignal: {
                    ...initialLiveSignal,
                    model: {
                        ...initialLiveSignal.model,
                        generationId: initialLiveSignal.model.generationId + 1,
                        revision: 0,
                        step: 0,
                    },
                },
            });
        });
        expect(screen.queryByText('Done')).not.toBeInTheDocument();

        act(() => {
            useTrainingStore.setState({
                latestLiveSignal: {
                    ...initialLiveSignal,
                    model: {
                        ...initialLiveSignal.model,
                        generationId: initialLiveSignal.model.generationId + 1,
                        revision: 1,
                        step: 1,
                    },
                },
            });
        });

        expect(await screen.findByText('Done')).toBeVisible();
        expect(screen.getByText('Connect rate to the loss curve')).toBeVisible();
        expect(screen.getByText('Step 2 of 4')).toBeVisible();
        expect(screen.getByRole('button', { name: 'Previous' })).toBeEnabled();
        expect(screen.getByRole('button', { name: 'Next lesson step' })).toBeEnabled();
    });

    it('updates a view completion in place while leaving Next enabled', async () => {
        const user = userEvent.setup();
        render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />);

        await user.selectOptions(
            screen.getByRole('combobox', { name: 'Guided lesson' }),
            'lesson-learning-rate-tuning',
        );
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await screen.findByText('Step 1 of 4');
        await user.click(screen.getByRole('button', { name: 'Next lesson step' }));
        expect(useLayoutStore.getState().workspaceTab).toBe('results');
        await user.click(screen.getByRole('button', { name: 'Next lesson step' }));

        expect(screen.getByText('Keep the model fixed')).toBeVisible();
        expect(screen.getByText(
            'Select Setup → Network, then check that the hidden-layer topology is unchanged.',
        )).toBeVisible();
        expect(screen.getByText('Done')).toBeInTheDocument();
        expect(useLayoutStore.getState().workspaceTab).toBe('setup');
        expect(screen.getByRole('button', { name: 'Previous' })).toBeEnabled();
        expect(screen.getByRole('button', { name: 'Next lesson step' })).toBeEnabled();

        act(() => useLayoutStore.getState().navigate('playground','setup'));
        expect(await screen.findByText('Done')).toBeVisible();
        expect(screen.getByText('Keep the model fixed')).toBeVisible();
        expect(screen.getByRole('button', { name: 'Previous' })).toBeEnabled();
        expect(screen.getByRole('button', { name: 'Next lesson step' })).toBeEnabled();

        act(() => useLayoutStore.getState().navigate('playground', 'results'));
        await waitFor(() => expect(screen.queryByText('Done')).not.toBeInTheDocument());
        expect(screen.getByText('Keep the model fixed')).toBeVisible();
    });

    it('shows Try this without a false Done state for a step with no completion rule', async () => {
        const user = userEvent.setup();
        render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />);
        await chooseXorLesson(user);

        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await screen.findByText('Step 1 of 4');
        await user.click(screen.getByRole('button', { name: 'Next lesson step' }));

        expect(screen.getByText('Try this')).toBeVisible();
        expect(screen.getByText(
            'Count the two hidden layers, then compare their neuron widths in the Network controls.',
        )).toBeVisible();
        expect(screen.queryByText('Done')).not.toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Next lesson step' })).toBeEnabled();
    });

    it('opens a hidden Beginner lesson target without changing audience mode', async () => {
        const user = userEvent.setup();
        useLayoutStore.setState({ audienceMode: 'beginner',  });
        render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />);

        await user.selectOptions(
            screen.getByRole('combobox', { name: 'Guided lesson' }),
            'lesson-feature-engineering-circle',
        );
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));

        await waitFor(() => {
            expect(useLayoutStore.getState()).toMatchObject({
                workspaceTab: 'setup', setupTab: 'network',
                audienceMode: 'beginner',
            });
        });
    });

    it('starts selected regression and multiclass lessons from their compiled contracts', async () => {
        const user = userEvent.setup();
        const { unmount } = render(
            <GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />,
        );

        const regression = getLessonDefinition('lesson-regression-plane-baseline')!;
        await user.selectOptions(screen.getByRole('combobox', { name: 'Guided lesson' }), regression.id);
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await waitFor(() => {
            expect(currentPreparedForTest()?.compiled.task.kind).toBe('regression');
        });
        expect(currentPreparedForTest()?.compiled.task).toMatchObject({
            dataset: 'reg-plane',
            outputSize: 1,
            outputActivation: 'linear',
        });

        unmount();
        resetLayout();
        resetTrainingTransactionState();
        render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />);
        const multiclass = getLessonDefinition('lesson-three-class-softmax')!;
        await user.selectOptions(screen.getByRole('combobox', { name: 'Guided lesson' }), multiclass.id);
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await waitFor(() => {
            expect(currentPreparedForTest()?.compiled.task.kind)
                .toBe('multiclass-classification');
        });
        expect(currentPreparedForTest()?.compiled.task).toMatchObject({
            dataset: 'three-class-clusters',
            outputSize: 3,
            outputActivation: 'softmax',
        });
        expect(screen.getByText('Three-Class Softmax Lab')).toBeInTheDocument();
    });

    it.each(PREPARED_PRESETS)('ends at each exact lesson destination starting from $id', async (source) => {
        const user = userEvent.setup();
        const viewResult = await usePlaygroundStore.getState().editView(() => ({
            showTestData: true,
            discretizeOutput: true,
        }));
        expect(viewResult.ok).toBe(true);
        const canonicalApplyRecipe = vi.fn((entry: Parameters<PlaygroundStore['applyRecipe']>[0]) => (
            originalApplyRecipe(entry)
        ));
        usePlaygroundStore.setState({ applyRecipe: canonicalApplyRecipe });

        for (const lesson of LESSON_DEFINITIONS) {
            const sourceResult = await usePlaygroundStore.getState().applyRecipe(source);
            expect(sourceResult.ok, `source ${source.id}`).toBe(true);
            resetLayout();
            resetTrainingTransactionState();

            const target = getLessonRecipe(lesson);
            const onReset = vi.fn();
            const onHighlightChange = vi.fn();
            const { unmount } = render(
                <GuidedLessonPanel
                    onReset={onReset}
                    onHighlightChange={onHighlightChange}
                />,
            );
            await user.selectOptions(screen.getByRole('combobox', { name: 'Guided lesson' }), lesson.id);
            await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));

            await waitFor(() => {
                expect(
                    currentPreparedForTest()?.identities.canonicalRecipeKey,
                    `${source.id}@${source.revision} -> ${lesson.id} (${target.id}@${target.revision})`,
                ).toBe(target.prepared.identities.canonicalRecipeKey);
                // A source recipe can already match before asynchronous start finishes.
                expect(onReset).toHaveBeenCalledTimes(1);
            });
            expect(currentPreparedForTest()?.identities.recipeFingerprint)
                .toBe(target.prepared.identities.recipeFingerprint);
            expect(currentPreparedForTest()?.document.view).toEqual({
                showTestData: true,
                discretizeOutput: true,
            });
            expect(onHighlightChange).toHaveBeenLastCalledWith(lesson.steps[0].target);
            expect(useLayoutStore.getState()).toMatchObject({
                activeLessonId: lesson.id,
                activeLessonStepIndex: 0,
            });
            expect(canonicalApplyRecipe).toHaveBeenLastCalledWith(target);

            unmount();
            useTrainingStore.getState().finishConfigChange();
        }
    }, 30_000);

    it('deduplicates double start and changes no lesson UI before preparation resolves', async () => {
        const user = userEvent.setup();
        const onReset = vi.fn();
        const onHighlightChange = vi.fn();
        const lesson = getLessonDefinition()!;
        const target = getLessonRecipe(lesson);
        const deferred = deferApplyCompletion(originalApplyRecipe);
        usePlaygroundStore.setState({ applyRecipe: deferred.applyRecipe });
        useLayoutStore.setState({ destination: 'lessons', workspaceTab: 'results', setupTab: 'network' });

        const { container } = render(
            <GuidedLessonPanel onReset={onReset} onHighlightChange={onHighlightChange} />,
        );
        const startButton = screen.getByRole('button', { name: 'Start lesson and reset' });
        await user.click(startButton);

        expect(deferred.applyRecipe).toHaveBeenCalledTimes(1);
        expect(deferred.applyRecipe).toHaveBeenCalledWith(target);
        expect(startButton).toBeDisabled();
        expect(useTrainingStore.getState()).toMatchObject({
            pendingConfigSource: 'preset',
            presetConfigLoading: true,
        });
        expect(onReset).not.toHaveBeenCalled();
        expect(onHighlightChange).not.toHaveBeenCalled();
        expect(useLayoutStore.getState()).toMatchObject({
            activeLessonId: null,
            activeLessonStepIndex: null,
            destination: 'lessons', workspaceTab: 'results', setupTab: 'network',
        });
        expect(container.querySelector('.guided-lesson')).not.toHaveClass('guided-lesson--active');

        await user.click(startButton);
        expect(deferred.applyRecipe).toHaveBeenCalledTimes(1);

        await act(async () => {
            deferred.release();
            await deferred.wait();
        });

        expect(onReset).toHaveBeenCalledTimes(1);
        expect(onHighlightChange).toHaveBeenLastCalledWith('data');
        expect(useLayoutStore.getState()).toMatchObject({
            activeLessonId: lesson.id,
            activeLessonStepIndex: 0,
            workspaceTab: 'setup', setupTab: 'dataset',

        });
        expect(container.querySelector('.guided-lesson')).toHaveClass('guided-lesson--active');
    });

    it('does not activate a stale lesson start after a newer recipe edit wins', async () => {
        const user = userEvent.setup();
        const onReset = vi.fn();
        const onHighlightChange = vi.fn();
        const target = getLessonRecipe(getLessonDefinition()!);
        const deferred = deferApplyCompletion(originalApplyRecipe);
        usePlaygroundStore.setState({ applyRecipe: deferred.applyRecipe });

        const { container } = render(
            <GuidedLessonPanel onReset={onReset} onHighlightChange={onHighlightChange} />,
        );
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await waitFor(() => {
            expect(currentPreparedForTest()?.identities.canonicalRecipeKey)
                .toBe(target.prepared.identities.canonicalRecipeKey);
        });
        let newerEdit!: Awaited<ReturnType<PlaygroundStore['editRecipe']>>;
        await act(async () => {
            useTrainingStore.getState().beginConfigChange('network');
            newerEdit = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setNoise(recipe, recipe.data.noise + 1),
            );
        });
        expect(newerEdit.ok).toBe(true);

        await act(async () => {
            deferred.release();
            await deferred.wait();
        });

        expect(onReset).not.toHaveBeenCalled();
        expect(onHighlightChange).not.toHaveBeenCalled();
        expect(useLayoutStore.getState()).toMatchObject({
            activeLessonId: null,
            activeLessonStepIndex: null,
        });
        expect(useTrainingStore.getState()).toMatchObject({
            pendingConfigSource: 'network',
            networkConfigLoading: true,
            configError: null,
        });
        expect(container.querySelector('.guided-lesson')).not.toHaveClass('guided-lesson--active');
    });

    it('does not activate an older same-target lesson result', async () => {
        const user = userEvent.setup();
        const onReset = vi.fn();
        const onHighlightChange = vi.fn();
        const target = getLessonRecipe(getLessonDefinition()!);
        const deferred = deferApplyCompletion(originalApplyRecipe);
        usePlaygroundStore.setState({ applyRecipe: deferred.applyRecipe });

        const { container } = render(
            <GuidedLessonPanel onReset={onReset} onHighlightChange={onHighlightChange} />,
        );
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await waitFor(() => {
            expect(currentPreparedForTest()?.identities.canonicalRecipeKey)
                .toBe(target.prepared.identities.canonicalRecipeKey);
        });
        await act(async () => {
            const newerResult = await originalApplyRecipe(target);
            expect(newerResult.ok).toBe(true);
        });

        await act(async () => {
            deferred.release();
            await deferred.wait();
        });

        expect(onReset).not.toHaveBeenCalled();
        expect(onHighlightChange).not.toHaveBeenCalled();
        expect(container.querySelector('.guided-lesson')).not.toHaveClass('guided-lesson--active');
    });

    it('does not report an older failure over a newer config transaction', async () => {
        const user = userEvent.setup();
        let resolveApply!: (result: ApplyResult) => void;
        const pending = new Promise<ApplyResult>((resolve) => {
            resolveApply = resolve;
        });
        usePlaygroundStore.setState({ applyRecipe: vi.fn(() => pending) });

        render(<GuidedLessonPanel onReset={vi.fn()} />);
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await act(async () => {
            useTrainingStore.getState().beginConfigChange('network');
            const newerEdit = await usePlaygroundStore.getState().editRecipe(
                (recipe) => setNoise(recipe, recipe.data.noise + 1),
            );
            expect(newerEdit.ok).toBe(true);
        });

        await act(async () => {
            resolveApply({
                ok: false,
                issues: [{ code: 'invalid-field', path: 'recipe', message: 'Obsolete failure' }],
            });
            await pending;
        });

        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
        expect(useTrainingStore.getState()).toMatchObject({
            pendingConfigSource: 'network',
            networkConfigLoading: true,
            presetConfigLoading: false,
            configError: null,
        });
    });

    it('does not activate or highlight after a pending lesson start unmounts', async () => {
        const user = userEvent.setup();
        const onReset = vi.fn();
        const onHighlightChange = vi.fn();
        const target = getLessonRecipe(getLessonDefinition()!);
        const deferred = deferApplyCompletion(originalApplyRecipe);
        usePlaygroundStore.setState({ applyRecipe: deferred.applyRecipe });

        const { unmount } = render(
            <GuidedLessonPanel onReset={onReset} onHighlightChange={onHighlightChange} />,
        );
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await waitFor(() => {
            expect(currentPreparedForTest()?.identities.canonicalRecipeKey)
                .toBe(target.prepared.identities.canonicalRecipeKey);
        });
        unmount();

        await act(async () => {
            deferred.release();
            await deferred.wait();
        });

        expect(onReset).not.toHaveBeenCalled();
        expect(onHighlightChange).toHaveBeenLastCalledWith(null);
        expect(useLayoutStore.getState()).toMatchObject({
            activeLessonId: null,
            activeLessonStepIndex: null,
        });
    });

    it('records a still-current preparation failure after the lesson panel unmounts', async () => {
        const user = userEvent.setup();
        let resolveApply!: (result: ApplyResult) => void;
        const pending = new Promise<ApplyResult>((resolve) => {
            resolveApply = resolve;
        });
        usePlaygroundStore.setState({ applyRecipe: vi.fn(() => pending) });

        const { unmount } = render(<GuidedLessonPanel onReset={vi.fn()} />);
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        unmount();

        await act(async () => {
            resolveApply({
                ok: false,
                issues: [{ code: 'invalid-field', path: 'recipe', message: 'Current failure' }],
            });
            await pending;
        });

        expect(useTrainingStore.getState()).toMatchObject({
            pendingConfigSource: null,
            presetConfigLoading: false,
            configErrorSource: 'preset',
            configError: 'recipe: Current failure',
        });
    });

    it('keeps the prior experiment and inactive UI with a persistent accessible error on failure', async () => {
        const user = userEvent.setup();
        const onReset = vi.fn();
        const onHighlightChange = vi.fn();
        const priorPrepared = currentPreparedForTest();
        usePlaygroundStore.setState({
            applyRecipe: vi.fn(async () => ({
                ok: false as const,
                issues: [{ code: 'invalid-field' as const, path: 'recipe', message: 'Deliberate failure' }],
            })),
        });
        useLayoutStore.setState({ destination: 'lessons', workspaceTab: 'results', setupTab: 'network' });

        const { container, rerender } = render(
            <GuidedLessonPanel onReset={onReset} onHighlightChange={onHighlightChange} />,
        );
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));

        const errorFeedback = await screen.findByText('recipe: Deliberate failure');
        expect(errorFeedback).toBeVisible();
        expect(errorFeedback.closest('[role="alert"]')).not.toBeNull();
        expect(currentPreparedForTest()).toBe(priorPrepared);
        expect(useTrainingStore.getState()).toMatchObject({
            pendingConfigSource: null,
            presetConfigLoading: false,
            configErrorSource: 'preset',
        });
        expect(onReset).not.toHaveBeenCalled();
        expect(onHighlightChange).not.toHaveBeenCalled();
        expect(useLayoutStore.getState()).toMatchObject({
            activeLessonId: null,
            activeLessonStepIndex: null,
            destination: 'lessons', workspaceTab: 'results', setupTab: 'network',
        });
        expect(container.querySelector('.guided-lesson')).not.toHaveClass('guided-lesson--active');

        rerender(<GuidedLessonPanel onReset={onReset} onHighlightChange={onHighlightChange} />);
        expect(screen.getByRole('alert')).toHaveTextContent('recipe: Deliberate failure');
        expect(screen.getByRole('button', { name: 'Start lesson and reset' })).toBeEnabled();
    });

    it('preserves explicit button semantics and keyboard lesson navigation', async () => {
        const user = userEvent.setup();
        render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />);
        await chooseXorLesson(user);

        const startButton = screen.getByRole('button', { name: 'Start lesson and reset' });
        expect(startButton).toHaveAttribute('type', 'button');
        await user.click(startButton);

        const nextButton = await screen.findByRole('button', { name: 'Next lesson step' });
        expect(screen.getByRole('button', { name: 'Previous' })).toHaveAttribute('type', 'button');
        nextButton.focus();
        await user.keyboard('{Enter}');
        expect(screen.getByText('Give the model capacity')).toBeInTheDocument();

        screen.getByRole('button', { name: 'Next lesson step' }).focus();
        await user.keyboard(' ');
        expect(screen.getByText('Use steady updates')).toBeInTheDocument();
    });

    it('collapses and expands without losing the selected revision-pinned lesson', async () => {
        const user = userEvent.setup();
        render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />);

        await user.selectOptions(
            screen.getByRole('combobox', { name: 'Guided lesson' }),
            'lesson-regression-plane-baseline',
        );
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await screen.findByText('Step 1 of 4');
        await user.click(screen.getByRole('button', { name: 'Collapse guided lesson drawer' }));
        expect(screen.getByRole('button', { name: 'Expand guided lesson drawer' }))
            .toHaveAttribute('aria-expanded', 'false');

        await user.click(screen.getByRole('button', { name: 'Expand guided lesson drawer' }));
        await user.click(screen.getByRole('button', { name: 'All lessons' }));
        expect(screen.getByRole('combobox', { name: 'Guided lesson' }))
            .toHaveValue('lesson-regression-plane-baseline');
    });

    it('opens on the first step when a lesson starts on a compact screen, and still collapses', async () => {
        mockCompactLessonDrawer(true);
        const user = userEvent.setup();
        render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />);

        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));

        expect(await screen.findByRole('button', { name: 'Next lesson step' })).toBeVisible();
        const collapse = screen.getByRole('button', { name: 'Collapse guided lesson drawer' });
        expect(collapse).toHaveAttribute('aria-expanded', 'true');

        await user.click(collapse);
        expect(screen.getByRole('button', { name: 'Expand guided lesson drawer' }))
            .toHaveAttribute('aria-expanded', 'false');
        expect(screen.queryByRole('button', { name: 'Next lesson step' })).not.toBeInTheDocument();
    });

    it('always shows the lesson library, without a drawer control, on compact screens', () => {
        mockCompactLessonDrawer(true);
        const { container } = render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />);

        expect(screen.getByRole('combobox', { name: 'Guided lesson' })).toBeVisible();
        expect(screen.getByRole('button', { name: 'Start lesson and reset' })).toBeVisible();
        expect(screen.queryByRole('button', { name: /guided lesson drawer/ })).not.toBeInTheDocument();
        expect(container.querySelector('.lesson-heading')).toBeNull();
    });

    it('shows preparation progress and failure in the compact library', async () => {
        mockCompactLessonDrawer(true);
        const user = userEvent.setup();
        let resolveApply!: (result: ApplyResult) => void;
        const pending = new Promise<ApplyResult>((resolve) => {
            resolveApply = resolve;
        });
        usePlaygroundStore.setState({ applyRecipe: vi.fn(() => pending) });
        render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />);

        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        expect(screen.getByRole('status')).toHaveTextContent('Preparing lesson');

        await act(async () => {
            resolveApply({
                ok: false,
                issues: [{ code: 'invalid-field', path: 'recipe', message: 'Compact failure' }],
            });
            await pending;
        });

        expect(screen.getByRole('alert')).toHaveTextContent('recipe: Compact failure');
        expect(screen.getByRole('button', { name: 'Retry lesson' })).toBeEnabled();
    });

    it('keeps the active panel drawer state across a visit to the library', async () => {
        const user = userEvent.setup();
        render(<GuidedLessonPanel onReset={vi.fn()} onHighlightChange={vi.fn()} />);
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await user.click(await screen.findByRole('button', { name: 'Collapse guided lesson drawer' }));

        act(() => useLayoutStore.getState().navigate('lessons'));
        expect(screen.queryByRole('button', { name: /guided lesson drawer/ })).not.toBeInTheDocument();
        await user.click(screen.getByRole('button', { name: 'Resume Single Neuron Linear Separator' }));

        expect(screen.getByRole('button', { name: 'Expand guided lesson drawer' }))
            .toHaveAttribute('aria-expanded', 'false');
        expect(screen.queryByRole('button', { name: 'Next lesson step' })).not.toBeInTheDocument();
    });

    it('clears the active highlight when an active lesson unmounts', async () => {
        const user = userEvent.setup();
        const onHighlightChange = vi.fn();
        const { unmount } = render(
            <GuidedLessonPanel onReset={vi.fn()} onHighlightChange={onHighlightChange} />,
        );

        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await waitFor(() => expect(onHighlightChange).toHaveBeenLastCalledWith('data'));
        unmount();

        expect(onHighlightChange).toHaveBeenLastCalledWith(null);
        expect(useLayoutStore.getState()).toMatchObject({
            activeLessonId: null,
            activeLessonStepIndex: null,
        });
    });
    it('browses details without replacing the active experiment or progress', async () => {
        const user = userEvent.setup();
        const onReset = vi.fn();
        render(<GuidedLessonPanel onReset={onReset} />);
        await chooseXorLesson(user);
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await user.click(await screen.findByRole('button', { name: 'Next lesson step' }));
        const prepared = currentPreparedForTest();
        await user.click(screen.getByRole('button', { name: 'All lessons' }));
        await user.selectOptions(screen.getByRole('combobox', { name: 'Guided lesson' }), 'lesson-circle-hidden-layer');
        expect(currentPreparedForTest()).toBe(prepared);
        expect(onReset).toHaveBeenCalledTimes(1);
        expect(useLayoutStore.getState()).toMatchObject({ activeLessonId: 'lesson-xor-hidden-layers', activeLessonStepIndex: 1 });
        await user.click(screen.getByRole('button', { name: 'Resume XOR Needs Hidden Layers' }));
        expect(screen.getByText('Step 2 of 4')).toBeVisible();
        expect(screen.getByText('Give the model capacity')).toBeVisible();
    });

    it('defers start and the entire step transition until the shared dirty-Setup guard proceeds', async () => {
        const user = userEvent.setup();
        let pending: (() => void) | undefined;
        const onNavigate = vi.fn((action: () => void) => { pending = action; });
        const onReset = vi.fn();
        render(<GuidedLessonPanel onReset={onReset} onNavigate={onNavigate} />);
        await chooseXorLesson(user);
        const prepared = currentPreparedForTest();
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        expect(onReset).not.toHaveBeenCalled();
        expect(currentPreparedForTest()).toBe(prepared);
        expect(useLayoutStore.getState().activeLessonId).toBeNull();
        await act(async () => { pending!(); });
        await screen.findByText('Step 1 of 4');
        await user.click(screen.getByRole('button', { name: 'Next lesson step' }));
        expect(useLayoutStore.getState()).toMatchObject({ setupTab: 'dataset', activeLessonStepIndex: 0 });
        expect(screen.getByText('Step 1 of 4')).toBeVisible();
        act(() => pending!());
        expect(useLayoutStore.getState()).toMatchObject({ setupTab: 'network', activeLessonStepIndex: 1 });
        await user.click(screen.getByRole('button', { name: 'Exit lesson' }));
        expect(useLayoutStore.getState().activeLessonId).not.toBeNull();
        act(() => pending!());
        expect(useLayoutStore.getState()).toMatchObject({ destination: 'lessons', activeLessonId: null });
    });

    it('captures pre-reset evidence even when reset clears it and rejects its later updates', async () => {
        const user = userEvent.setup();
        useTrainingStore.setState({ latestLiveSignal: initialLiveSignal });
        render(<GuidedLessonPanel onReset={() => useTrainingStore.getState().resetEvidence()} />);
        await user.selectOptions(screen.getByRole('combobox', { name: 'Guided lesson' }), 'lesson-learning-rate-tuning');
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await user.click(await screen.findByRole('button', { name: 'Next lesson step' }));
        act(() => useTrainingStore.setState({ latestLiveSignal: { ...initialLiveSignal, model: { ...initialLiveSignal.model, step: 100, revision: 100 } } }));
        expect(screen.queryByText('Done')).not.toBeInTheDocument();
        act(() => useTrainingStore.setState({ latestLiveSignal: { ...initialLiveSignal, model: { ...initialLiveSignal.model, generationId: initialLiveSignal.model.generationId + 1, step: 1, revision: 1 } } }));
        expect(screen.getByText('Done')).toBeVisible();
    });

    it('locks Exit and step transitions while a delayed restart prepares, then resets accurate progress once', async () => {
        const user = userEvent.setup();
        const onReset = vi.fn();
        render(<GuidedLessonPanel onReset={onReset} />);
        await chooseXorLesson(user);
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await user.click(await screen.findByRole('button', { name: 'Next lesson step' }));
        const deferred = deferApplyCompletion(originalApplyRecipe);
        act(() => usePlaygroundStore.setState({ applyRecipe: deferred.applyRecipe }));
        await user.click(screen.getByText('Restart lesson', { selector: 'summary' }));
        await user.click(screen.getByRole('button', { name: 'Restart lesson and reset' }));
        for (const name of ['Exit lesson', 'Previous', 'Next lesson step', 'All lessons', 'Show me →']) {
            const button = screen.getByRole('button', { name });
            expect(button).toBeDisabled();
            await user.click(button);
        }
        expect(screen.getByRole('status')).toHaveTextContent('Preparing lesson');
        expect(useLayoutStore.getState()).toMatchObject({ activeLessonStepIndex: 1, setupTab: 'network' });
        expect(onReset).toHaveBeenCalledTimes(1);
        await act(async () => { deferred.release(); await deferred.wait(); });
        expect(onReset).toHaveBeenCalledTimes(2);
        expect(screen.getByText('Step 1 of 4')).toBeVisible();
        expect(useLayoutStore.getState()).toMatchObject({ activeLessonStepIndex: 0, setupTab: 'dataset' });
        await user.click(screen.getByRole('button', { name: 'Exit lesson' }));
        expect(useLayoutStore.getState()).toMatchObject({ activeLessonId: null, destination: 'lessons' });
    });

    it('locks Resume while delayed replacement prepares and activates only the selected replacement', async () => {
        const user = userEvent.setup();
        const onReset = vi.fn();
        render(<GuidedLessonPanel onReset={onReset} />);
        await chooseXorLesson(user);
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        await user.click(await screen.findByRole('button', { name: 'Next lesson step' }));
        await user.click(screen.getByRole('button', { name: 'All lessons' }));
        await user.selectOptions(screen.getByRole('combobox', { name: 'Guided lesson' }), 'lesson-circle-hidden-layer');
        const deferred = deferApplyCompletion(originalApplyRecipe);
        act(() => usePlaygroundStore.setState({ applyRecipe: deferred.applyRecipe }));
        await user.click(screen.getByRole('button', { name: 'Start lesson and reset' }));
        const resume = screen.getByRole('button', { name: 'Resume XOR Needs Hidden Layers' });
        expect(resume).toBeDisabled();
        await user.click(resume);
        expect(useLayoutStore.getState()).toMatchObject({ destination: 'lessons', activeLessonId: 'lesson-xor-hidden-layers', activeLessonStepIndex: 1 });
        expect(onReset).toHaveBeenCalledTimes(1);
        await act(async () => { deferred.release(); await deferred.wait(); });
        expect(onReset).toHaveBeenCalledTimes(2);
        expect(useLayoutStore.getState()).toMatchObject({ destination: 'playground', activeLessonId: 'lesson-circle-hidden-layer', activeLessonStepIndex: 0 });
        expect(currentPreparedForTest()?.identities.recipeFingerprint).toBe(getLessonRecipe(getLessonDefinition('lesson-circle-hidden-layer')!).prepared.identities.recipeFingerprint);
    });

});
