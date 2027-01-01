// A "revision witness": the id of the latest saved-run write, kept in IndexedDB.
// WebKit updates each tab's localStorage copy asynchronously, so the next lock
// owner can still read old bytes; IndexedDB is not stale under the lock.

export interface RevisionWitness {
    read: () => Promise<string | null>;
    /** False when the witness is off or the operation failed or timed out. */
    write: (revision: string | null) => Promise<boolean>;
}

const DATABASE = 'nn-playground-experiment-memory';
const STORE = 'revision';
const KEY = 'latest';

/** Never rejects: after one failure it stays off, and saving goes on without it. */
export function createIndexedDbRevisionWitness(timeoutMs = 2000): RevisionWitness {
    let off = false;

    const run = (
        mode: IDBTransactionMode,
        operation: (store: IDBObjectStore) => IDBRequest,
    ): Promise<{ value: unknown } | undefined> => new Promise((resolve) => {
        if (off) return resolve(undefined);
        let database: IDBDatabase | undefined;
        let transaction: IDBTransaction | undefined;
        let settled = false;
        const finish = (result?: { value: unknown }) => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            database?.close();
            resolve(result);
        };
        const fail = () => {
            off = true;
            try { transaction?.abort(); } catch { /* Already finished. */ }
            finish();
        };
        const timer = setTimeout(fail, timeoutMs);
        try {
            const open = indexedDB.open(DATABASE, 1);
            open.onupgradeneeded = () => { open.result.createObjectStore(STORE); };
            open.onblocked = open.onerror = fail;
            open.onsuccess = () => {
                database = open.result;
                if (settled) return database.close();
                try {
                    transaction = database.transaction(STORE, mode);
                    const request = operation(transaction.objectStore(STORE));
                    transaction.oncomplete = () => finish({ value: request.result });
                    transaction.onerror = transaction.onabort = fail;
                } catch {
                    fail();
                }
            };
        } catch {
            fail();
        }
    });

    return {
        read: async () => {
            const value = (await run('readonly', (store) => store.get(KEY)))?.value;
            return typeof value === 'string' ? value : null;
        },
        write: async (revision) => (
            await run('readwrite', (store) => (
                revision === null ? store.delete(KEY) : store.put(revision, KEY)
            )) !== undefined
        ),
    };
}

export const indexedDbRevisionWitness = createIndexedDbRevisionWitness();
