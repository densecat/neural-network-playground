import { describe, expect, it } from 'vitest';
import {
    generateDatasetV2,
    getActiveFeatures,
    Network,
    PRNG,
    transformDataset,
} from '@nn-playground/engine';
import {
    prepareExperimentDocument,
    type StandardExperimentRecipeV2,
} from '@nn-playground/shared';
import { getLessonDefinition, getLessonRecipe } from './lessonRegistry.ts';

const LESSON = getLessonDefinition('lesson-spiral-depth')!;
const RECIPE = getLessonRecipe(LESSON).recipe;

/** Seed 42 is what a learner gets; the others show the recipe does not depend on it. */
const SEEDS = Array.from({ length: 12 }, (_, index) => 42 + index);
const MAX_STEPS = 2_000;
const CHECK_EVERY = 25;
/** The accuracy on unseen dots at which Play says "Got it." */
const SOLVED = 0.95;

/** Trains in the worker's batch order; returns the first solved step, or null when it stalls. */
async function stepsToSolve(recipe: StandardExperimentRecipeV2, seed: number): Promise<number | null> {
    const prepared = await prepareExperimentDocument({
        kind: 'nn-playground-experiment',
        schemaVersion: 2,
        recipe: {
            ...recipe,
            data: { ...recipe.data, seed },
            model: { ...recipe.model, seed },
        },
        view: { showTestData: false, discretizeOutput: false },
    });
    if (!prepared.ok) throw new Error(JSON.stringify(prepared.issues));

    const { compiled } = prepared.value;
    const { train, test } = generateDatasetV2({ ...compiled.data });
    const features = getActiveFeatures(compiled.features);
    const trainInputs = transformDataset(train, features);
    const trainTargets = train.map((point) => [point.label]);
    const testInputs = transformDataset(test, features);
    const network = new Network(compiled.network, compiled.network.seed);
    const order = trainInputs.map((_, index) => index);
    const shuffler = new PRNG((compiled.data.seed + 1234) >>> 0);
    shuffler.shuffle(order);

    let start = 0;
    for (let step = 1; step <= MAX_STEPS; step++) {
        if (start === order.length) {
            start = 0;
            shuffler.shuffle(order);
        }
        const end = Math.min(start + compiled.training.batchSize, order.length);
        network.trainBatchIndexedV2(trainInputs, trainTargets, order, start, end, compiled.training);
        start = end;
        if (step % CHECK_EVERY !== 0) continue;
        const correct = testInputs.filter(
            (input, index) => (network.predict(input)[0] >= 0.5 ? 1 : 0) === test[index].label,
        ).length;
        if (correct / test.length >= SOLVED) return step;
    }
    return null;
}

const solveAll = (recipe: StandardExperimentRecipeV2) => (
    Promise.all(SEEDS.map((seed) => stepsToSolve(recipe, seed)))
);
const stalls = (results: readonly (number | null)[]) => results.filter((step) => step === null).length;

describe('spiral lesson', () => {
    it('is solved from every tested seed', async () => {
        const results = await solveAll(RECIPE);
        expect(stalls(results), `steps to solve by seed: ${results.join(', ')}`).toBe(0);
    });

    it('needs the depth its title promises', async () => {
        const shallow = await solveAll({
            ...RECIPE,
            model: { ...RECIPE.model, hiddenLayers: [RECIPE.model.hiddenLayers[0]] },
        });
        expect(stalls(shallow)).toBe(SEEDS.length);
    });

    it('states the learning rate it uses, and a larger one is less reliable', async () => {
        const step = LESSON.steps.find(({ id }) => id === 'slow-spiral-learning')!;
        expect(step.tryThis).toContain(`uses ${RECIPE.training.learningRate}.`);

        const faster = await solveAll({
            ...RECIPE,
            training: { ...RECIPE.training, learningRate: RECIPE.training.learningRate * 3 },
        });
        expect(stalls(faster)).toBeGreaterThan(0);
    });

    it('tells the learner to keep training until it is solved', () => {
        expect(LESSON.steps.at(-1)!.tryThis).toMatch(/^Select Play\b.*Got it/);
    });
});
