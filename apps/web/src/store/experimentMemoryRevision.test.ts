import { afterEach, describe, expect, it, vi } from 'vitest';
import { createIndexedDbRevisionWitness } from './experimentMemoryRevision.ts';

// The working IndexedDB path is covered by the browser suite; jsdom has none.
describe('IndexedDB revision witness', () => {
    afterEach(() => vi.unstubAllGlobals());

    it('resolves empty when IndexedDB is missing', async () => {
        vi.stubGlobal('indexedDB', undefined);
        const witness = createIndexedDbRevisionWitness();
        await expect(witness.write('revision')).resolves.toBe(false);
        await expect(witness.read()).resolves.toBeNull();
    });

    it('stays off after an operation times out', async () => {
        const open = vi.fn(() => ({}));
        vi.stubGlobal('indexedDB', { open });
        const witness = createIndexedDbRevisionWitness(5);
        await expect(witness.read()).resolves.toBeNull();
        await expect(witness.write('revision')).resolves.toBe(false);
        expect(open).toHaveBeenCalledOnce();
    });
});
