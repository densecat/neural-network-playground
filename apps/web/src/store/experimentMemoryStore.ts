import { useStore } from 'zustand';
import { createStore } from 'zustand/vanilla';
import {
    parseExperimentMemoryEnvelopeV2,
    prepareExperimentMemoryWriteV2,
    EXPERIMENT_MEMORY_MAX_RECORDS,
    validateExperimentRunRecordV2,
} from '@nn-playground/shared';
import type {
    IncompatibleExperimentMemoryEnvelopeV2,
    ExperimentMemoryIssue,
    ExperimentMemoryReadResultV2,
    ExperimentRunRecordV2,
    RejectedExperimentRunRecordV2,
} from '@nn-playground/shared';
import { indexedDbRevisionWitness } from './experimentMemoryRevision.ts';
import type { RevisionWitness } from './experimentMemoryRevision.ts';

export const EXPERIMENT_MEMORY_STORAGE_KEY = 'nn-playground-experiment-memory-v2';
export const LEGACY_EXPERIMENT_MEMORY_STORAGE_KEY = 'nn-playground-experiment-memory';
const REVISION_STORAGE_KEY = `${EXPERIMENT_MEMORY_STORAGE_KEY}-revision`;

export interface ExperimentMemoryStore {
    hydrationStatus: 'loading' | 'ready';
    records: readonly ExperimentRunRecordV2[];
    rejectedRecords: readonly RejectedExperimentRunRecordV2[];
    incompatibleEnvelope: IncompatibleExperimentMemoryEnvelopeV2 | null;
    legacyRaw: string | null;
    legacyNoticeDismissed: boolean;
    persistenceError: ExperimentMemoryIssue | null;
    /** Exact worker-authored artifact retained for retry; never recaptured. */
    pendingSave: ExperimentRunRecordV2 | null;
    hydrate: () => Promise<void>;
    saveRecord: (record: ExperimentRunRecordV2) => Promise<boolean>;
    retryPersistence: () => Promise<boolean>;
    dismissPersistenceError: () => void;
    discardPendingSave: () => Promise<void>;
    renameRecord: (id: string, title: string, now?: () => Date) => Promise<boolean>;
    removeRecord: (id: string) => Promise<boolean>;
    clearRecords: () => Promise<boolean>;
    deleteRejectedRecord: (sourceIndex: number) => Promise<boolean>;
    deleteIncompatibleEnvelope: (reviewedRaw?: string) => Promise<boolean>;
    dismissLegacyNotice: () => void;
    deleteLegacyStorage: (reviewedRaw?: string) => Promise<boolean>;
}

function storageIssue(error: unknown): ExperimentMemoryIssue {
    const quota = error instanceof DOMException && error.name === 'QuotaExceededError';
    return Object.freeze({
        code: quota ? 'resource-limit' : 'invalid-field',
        path: '$',
        message: quota
            ? 'Storage quota was exceeded. Delete saved records or free browser storage, then retry.'
            : `Saving experiment memory failed: ${error instanceof Error ? error.message : String(error)}`,
    });
}

function firstIssue(
    issues: readonly ExperimentMemoryIssue[],
    fallback: string,
): ExperimentMemoryIssue {
    return issues[0] ?? Object.freeze({
        code: 'invalid-field' as const,
        path: '$',
        message: fallback,
    });
}

function incompatibleEnvelopeWriteIssue(): ExperimentMemoryIssue {
    return Object.freeze({
        code: 'unsupported-version',
        path: '$',
        message: 'Saving is blocked by incompatible saved-run data. Download and delete the incompatible saved-run file, then retry saving.',
    });
}

export function createExperimentMemoryStore(witness: RevisionWitness = indexedDbRevisionWitness) {
    let queue: Promise<void> = Promise.resolve();

    function enqueue<T>(operation: () => Promise<T>): Promise<T> {
        const pending = queue.then(operation, operation);
        queue = pending.then(() => undefined, () => undefined);
        return pending;
    }

    const store = createStore<ExperimentMemoryStore>((set, get) => {
        // A private binding, never a record-ID cache or an editable store snapshot.
        let persisted: { raw: string; parsed: ExperimentMemoryReadResultV2 } | null = null;
        const readStorage = async (): Promise<boolean> => {
            const previous = get();
            let legacyRaw: string | null = null;
            let raw: string | null = null;
            try {
                legacyRaw = window.localStorage.getItem(LEGACY_EXPERIMENT_MEMORY_STORAGE_KEY);
                raw = window.localStorage.getItem(EXPERIMENT_MEMORY_STORAGE_KEY);
            } catch (error) {
                set({
                    hydrationStatus: 'ready',
                    records: previous.records,
                    rejectedRecords: previous.rejectedRecords,
                    incompatibleEnvelope: previous.incompatibleEnvelope,
                    legacyRaw,
                    legacyNoticeDismissed: previous.legacyNoticeDismissed
                        && previous.legacyRaw === legacyRaw,
                    persistenceError: previous.persistenceError ?? storageIssue(error),
                    pendingSave: previous.pendingSave,
                });
                return false;
            }

            if (raw === null) {
                persisted = null;
                set({
                    hydrationStatus: 'ready',
                    records: Object.freeze([]),
                    rejectedRecords: Object.freeze([]),
                    incompatibleEnvelope: null,
                    legacyRaw,
                    legacyNoticeDismissed: previous.legacyNoticeDismissed
                        && previous.legacyRaw === legacyRaw,
                    persistenceError: previous.persistenceError,
                    pendingSave: previous.pendingSave,
                });
                return true;
            }

            const parsed = persisted?.raw === raw
                ? persisted.parsed
                : await parseExperimentMemoryEnvelopeV2(raw);
            persisted = { raw, parsed };
            set({
                hydrationStatus: 'ready',
                records: parsed.records,
                rejectedRecords: parsed.rejectedRecords,
                incompatibleEnvelope: parsed.incompatibleEnvelope,
                legacyRaw,
                legacyNoticeDismissed: previous.legacyNoticeDismissed
                    && previous.legacyRaw === legacyRaw,
                persistenceError: previous.persistenceError ?? (
                    parsed.envelopeIssues.length > 0
                        ? firstIssue(parsed.envelopeIssues, 'Saved experiment memory is incompatible.')
                        : null
                ),
                pendingSave: previous.pendingSave,
            });
            return true;
        };

        // WebKit can grant the lock before this tab's localStorage has the last
        // write. Wait, yielding to the event loop, until the witnessed revision shows.
        const readCurrent = async (): Promise<boolean> => {
            const expected = await witness.read();
            if (expected !== null) {
                try {
                    const deadline = Date.now() + 2000;
                    let seen = window.localStorage.getItem(REVISION_STORAGE_KEY);
                    while (seen !== expected && Date.now() < deadline) {
                        // Hidden tabs throttle timers; a storage event ends the wait sooner.
                        await new Promise<void>((resolve) => {
                            const done = () => {
                                clearTimeout(timer);
                                window.removeEventListener('storage', done);
                                resolve();
                            };
                            const timer = setTimeout(done, 5);
                            window.addEventListener('storage', done);
                        });
                        seen = window.localStorage.getItem(REVISION_STORAGE_KEY);
                    }
                    // Storage was cleared or a write was lost: do not wait again.
                    if (seen !== expected) await witness.write(seen);
                } catch {
                    // readStorage reports inaccessible storage.
                }
            }
            return readStorage();
        };

        // Every saved-run write or removal. The witness goes first, so a tab closed
        // mid-save cannot leave an unwitnessed write. False: the bytes had changed.
        const commit = async (expected: string | null, next: string | null): Promise<boolean> => {
            const previous = window.localStorage.getItem(REVISION_STORAGE_KEY);
            const revision = crypto.randomUUID();
            const witnessed = await witness.write(revision);
            try {
                if (window.localStorage.getItem(EXPERIMENT_MEMORY_STORAGE_KEY) !== expected) {
                    await witness.write(previous);
                    return false;
                }
                if (next === null) window.localStorage.removeItem(EXPERIMENT_MEMORY_STORAGE_KEY);
                else window.localStorage.setItem(EXPERIMENT_MEMORY_STORAGE_KEY, next);
            } catch (error) {
                await witness.write(previous);
                throw error;
            }
            // Unwitnessed: a new companion value would never match, and would stall other tabs.
            if (!witnessed) return true;
            // Data first: writes arrive in order, so a visible revision implies its data.
            try {
                window.localStorage.setItem(REVISION_STORAGE_KEY, revision);
            } catch {
                await witness.write(previous);
            }
            return true;
        };

        // All tabs use the same origin-scoped lock. Re-read after acquiring it:
        // storage events refresh views, but cannot coordinate read/modify/write.
        const mutate = async (
            operation: () => Promise<boolean>,
            pendingSaveOnFailure: ExperimentRunRecordV2 | null = get().pendingSave,
        ): Promise<boolean> => {
            try {
                if (!navigator.locks) {
                    throw new Error('Safe saving requires Web Locks support. Open this app over HTTPS or localhost in a current browser.');
                }
                return await navigator.locks.request(EXPERIMENT_MEMORY_STORAGE_KEY, async () => {
                    if (!await readCurrent()) {
                        set({ pendingSave: pendingSaveOnFailure });
                        return false;
                    }
                    return operation();
                });
            } catch (error) {
                set({ persistenceError: storageIssue(error), pendingSave: pendingSaveOnFailure });
                return false;
            }
        };

        const persistCandidate = async (
            records: readonly ExperimentRunRecordV2[],
            rejectedRecords: readonly RejectedExperimentRunRecordV2[],
            pendingSaveOnFailure: ExperimentRunRecordV2 | null,
            pendingSaveOnSuccess: ExperimentRunRecordV2 | null,
            removeRejectedIndex?: number,
        ): Promise<boolean> => {
            if (get().incompatibleEnvelope !== null) {
                set({
                    persistenceError: incompatibleEnvelopeWriteIssue(),
                    pendingSave: pendingSaveOnFailure,
                });
                return false;
            }
            let raw: string;
            let verified: ExperimentMemoryReadResultV2;
            if (removeRejectedIndex !== undefined && persisted
                && records.length + rejectedRecords.length >= EXPERIMENT_MEMORY_MAX_RECORDS) {
                // Recovery only: remove exactly the explicitly rejected member of
                // an already-overfull file, without allowing an over-limit save.
                const source = persisted.parsed.rejectedRecords.find((entry) => entry.sourceIndex === removeRejectedIndex);
                if (!source) return false;
                const envelope = JSON.parse(persisted.raw) as { records: unknown[] };
                if (JSON.stringify(envelope.records[removeRejectedIndex]) !== source.rawJson) return false;
                envelope.records.splice(removeRejectedIndex, 1);
                raw = JSON.stringify(envelope);
                verified = await parseExperimentMemoryEnvelopeV2(raw);
            } else {
                const serialized = await prepareExperimentMemoryWriteV2(
                    records,
                    rejectedRecords.map((entry) => entry.rawJson),
                );
                if (!serialized.ok) {
                    set({
                        persistenceError: firstIssue(serialized.issues, 'Experiment memory validation failed.'),
                        pendingSave: pendingSaveOnFailure,
                    });
                    return false;
                }

                raw = serialized.value.json;
                // Rejected siblings (duplicates in particular) can change status
                // when a valid sibling moves or is deleted. Recheck those cases.
                verified = rejectedRecords.length ? await parseExperimentMemoryEnvelopeV2(raw) : {
                    records: serialized.value.records,
                    rejectedRecords: Object.freeze([]),
                    incompatibleEnvelope: null,
                    envelopeIssues: Object.freeze([]),
                };
            }
            if (verified.records.length !== records.length || verified.rejectedRecords.length !== rejectedRecords.length
                || verified.rejectedRecords.some((row, index) => row.rawJson !== rejectedRecords[index].rawJson)) {
                set({
                    persistenceError: firstIssue([], 'Delete the affected rejected records first. This change would otherwise restore rejected saved-run data.'),
                    pendingSave: pendingSaveOnFailure,
                });
                return false;
            }
            if (verified.envelopeIssues.length > 0) {
                set({
                    persistenceError: firstIssue(
                        verified.envelopeIssues,
                        'Serialized experiment memory could not be verified.',
                    ),
                    pendingSave: pendingSaveOnFailure,
                });
                return false;
            }

            try {
                // Detect an older/uncoordinated client changing bytes while validation awaited.
                if (!await commit(persisted?.raw ?? null, raw)) {
                    throw new Error('Saved-run storage changed during saving. Retry with the latest saved runs.');
                }
                persisted = { raw, parsed: verified };
            } catch (error) {
                set({ persistenceError: storageIssue(error), pendingSave: pendingSaveOnFailure });
                return false;
            }

            set((previous) => ({
                records: verified.records,
                rejectedRecords: verified.rejectedRecords,
                incompatibleEnvelope: null,
                persistenceError: pendingSaveOnSuccess === null
                    ? null
                    : previous.persistenceError,
                pendingSave: pendingSaveOnSuccess,
            }));
            return true;
        };

        return {
            hydrationStatus: 'loading',
            records: Object.freeze([]),
            rejectedRecords: Object.freeze([]),
            incompatibleEnvelope: null,
            legacyRaw: null,
            legacyNoticeDismissed: false,
            persistenceError: null,
            pendingSave: null,

            hydrate: () => enqueue(async () => {
                try {
                    if (navigator.locks) await navigator.locks.request(EXPERIMENT_MEMORY_STORAGE_KEY, readCurrent);
                    else await readStorage();
                } catch (error) {
                    set({ hydrationStatus: 'ready', persistenceError: storageIssue(error) });
                }
            }),

            saveRecord: (record) => {
                if (get().pendingSave !== null) {
                    return Promise.resolve(false);
                }
                // Validation takes its defensive JSON snapshot synchronously,
                // before this call returns control to caller-owned code.
                const validation = validateExperimentRunRecordV2(record);
                return enqueue(async () => {
                    const validated = await validation;
                    if (!validated.ok) {
                        set({
                            persistenceError: firstIssue(
                                validated.issues,
                                'Experiment memory validation failed.',
                            ),
                        });
                        return false;
                    }
                    const artifact = validated.value;
                    if (get().pendingSave !== null) return false;
                    return mutate(async () => {
                        const state = get();
                        if (state.pendingSave !== null) return false;
                        const candidate = [
                            artifact,
                            ...state.records.filter((existing) => existing.id !== artifact.id),
                        ];
                        return persistCandidate(
                            candidate,
                            state.rejectedRecords,
                            artifact,
                            null,
                        );
                    }, artifact);
                });
            },

            retryPersistence: () => enqueue(() => mutate(async () => {
                const state = get();
                if (!state.pendingSave) return false;
                const candidate = [
                    state.pendingSave,
                    ...state.records.filter((existing) => existing.id !== state.pendingSave?.id),
                ];
                return persistCandidate(
                    candidate,
                    state.rejectedRecords,
                    state.pendingSave,
                    null,
                );
            })),

            dismissPersistenceError: () => set({ persistenceError: null }),

            discardPendingSave: () => enqueue(async () => {
                set({ pendingSave: null, persistenceError: null });
            }),

            renameRecord: (id, title, now = () => new Date()) => enqueue(() => mutate(async () => {
                const state = get();
                const trimmed = title.trim();
                const record = state.records.find((entry) => entry.id === id);
                if (!record) return false;
                const renamed: ExperimentRunRecordV2 = {
                    ...record,
                    updatedAt: now().toISOString(),
                    ...(trimmed ? { title: trimmed } : {}),
                };
                if (!trimmed) delete (renamed as { title?: string }).title;
                const candidate = state.records.map((entry) => entry.id === id ? renamed : entry);
                return persistCandidate(
                    candidate,
                    state.rejectedRecords,
                    state.pendingSave,
                    state.pendingSave,
                );
            })),

            removeRecord: (id) => enqueue(() => mutate(async () => {
                const state = get();
                return persistCandidate(
                    state.records.filter((record) => record.id !== id),
                    state.rejectedRecords,
                    state.pendingSave,
                    state.pendingSave,
                );
            })),

            clearRecords: () => enqueue(() => mutate(async () => {
                const state = get();
                return persistCandidate(
                    [],
                    state.rejectedRecords,
                    state.pendingSave,
                    state.pendingSave,
                );
            })),

            deleteRejectedRecord: (sourceIndex) => {
                const target = get().rejectedRecords.find((record) => record.sourceIndex === sourceIndex);
                return enqueue(() => mutate(async () => {
                    const state = get();
                    const index = state.rejectedRecords.findIndex((record) => record.rawJson === target?.rawJson);
                    const candidate = state.rejectedRecords.filter((_, position) => position !== index);
                    if (candidate.length === state.rejectedRecords.length) return false;
                    return persistCandidate(
                        state.records,
                        candidate,
                        state.pendingSave,
                        state.pendingSave,
                        state.rejectedRecords[index].sourceIndex,
                    );
                }));
            },

            deleteIncompatibleEnvelope: (reviewedRaw) => {
                const target = reviewedRaw ?? get().incompatibleEnvelope?.rawJson;
                return enqueue(() => mutate(async () => {
                    const state = get();
                    if (state.incompatibleEnvelope === null) return false;
                    try {
                        if (!await commit(target ?? null, null)) {
                            set({
                                persistenceError: Object.freeze({
                                    code: 'invalid-field',
                                    path: '$',
                                    message: 'Saved-run storage changed before deletion. Reload before trying again.',
                                }),
                            });
                            return false;
                        }
                    } catch (error) {
                        set({ persistenceError: storageIssue(error) });
                        return false;
                    }
                    persisted = null;
                    set({
                        records: Object.freeze([]),
                        rejectedRecords: Object.freeze([]),
                        incompatibleEnvelope: null,
                        persistenceError: null,
                    });
                    return true;
                }));
            },

            dismissLegacyNotice: () => set({ legacyNoticeDismissed: true }),

            deleteLegacyStorage: (reviewedRaw) => {
                const target = reviewedRaw ?? get().legacyRaw;
                return enqueue(() => mutate(async () => {
                    if (target === null) return false;
                    if (window.localStorage.getItem(LEGACY_EXPERIMENT_MEMORY_STORAGE_KEY) !== target) {
                        throw new Error('Earlier saved-run storage changed before deletion. Review the latest file before trying again.');
                    }
                    window.localStorage.removeItem(LEGACY_EXPERIMENT_MEMORY_STORAGE_KEY);
                    set({ legacyRaw: null, legacyNoticeDismissed: false });
                    return true;
                }));
            },
        };
    });

    void store.getState().hydrate();
    return store;
}

const experimentMemoryStore = createExperimentMemoryStore();

type Selector<T> = (state: ExperimentMemoryStore) => T;
type ExperimentMemoryStoreHook = {
    (): ExperimentMemoryStore;
    <T>(selector: Selector<T>): T;
} & typeof experimentMemoryStore;

const boundUseExperimentMemoryStore = ((selector?: Selector<unknown>) => (
    selector ? useStore(experimentMemoryStore, selector) : useStore(experimentMemoryStore)
)) as ExperimentMemoryStoreHook;

export const useExperimentMemoryStore = Object.assign(boundUseExperimentMemoryStore, experimentMemoryStore);
