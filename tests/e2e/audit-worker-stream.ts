import type { Page } from '@playwright/test';

type Barrier = 'terminal' | 'manual' | 'step-batch' | 'initial-plots';
declare global {
    interface Window {
        streamProbe: {
            barrier?: Barrier;
            holding: boolean;
            starts: number;
            stops: number;
            release(): Promise<void>;
        };
    }
}

/**
 * Controlled scheduling, not an app fixture. Delay a suffix of one real worker
 * port while independent RPC replies continue. Call the original listener with
 * the original events in FIFO order, one per task; never manufacture a payload.
 * The page-local wrapper is discarded with the isolated test context.
 */
export async function observeStream(page: Page) {
    await page.addInitScript(() => {
        const queue: Array<() => void> = [];
        let port: MessagePort | undefined;
        const scheduler = new MessageChannel();
        const probe: Window['streamProbe'] = window.streamProbe = {
            holding: false, starts: 0, stops: 0,
            release() {
                if (!port || !queue.length) throw new Error('Expected a real worker event');
                return new Promise<void>((resolve) => {
                    scheduler.port1.onmessage = () => {
                        const deliver = queue.shift();
                        if (!deliver) {
                            port = undefined;
                            probe.holding = false;
                            resolve();
                            return;
                        }
                        deliver();
                        scheduler.port2.postMessage(null);
                    };
                    scheduler.port2.postMessage(null);
                });
            },
        };
        const prototype = MessagePort.prototype;
        const add = prototype.addEventListener;
        const remove = prototype.removeEventListener;
        const wrappers = new WeakMap<EventListener, EventListener>();
        Object.assign(prototype, {
            addEventListener(this: MessagePort, type: string, listener: EventListener, options?: AddEventListenerOptions) {
                if (type !== 'message' || typeof listener !== 'function') return add.call(this, type, listener, options);
                const wrapped = function (this: MessagePort, event: Event) {
                    const m = (event as MessageEvent).data;
                    const paused = m?.type === 'status' && m.status === 'paused';
                    if (paused && !m.pauseReason) probe.stops++;
                    if (m?.type === 'status' && m.status === 'running') probe.starts++;
                    if ((probe.barrier === 'terminal' && paused && m.pauseReason === 'max-steps')
                        || (probe.barrier === 'manual' && paused && !m.pauseReason)
                        || (probe.barrier === 'step-batch' && m?.type === 'evidence' && m.liveSignal?.model.step === 1)
                        || (probe.barrier === 'initial-plots' && m?.type === 'snapshot' && m.model?.step === 0 && m.artifacts?.neuronGrids)) {
                        probe.barrier = undefined;
                        probe.holding = true;
                        port = event.currentTarget as MessagePort;
                    }
                    if (port === this) queue.push(() => listener.call(this, event));
                    else listener.call(this, event);
                };
                wrappers.set(listener, wrapped);
                add.call(this, type, wrapped, options);
            },
            removeEventListener(this: MessagePort, type: string, listener: EventListener, options?: EventListenerOptions) {
                remove.call(this, type, type === 'message' ? (wrappers.get(listener) ?? listener) : listener, options);
            },
        });
    });
}

export const arm = (page: Page, barrier: Barrier) => page.evaluate((name) => {
    window.streamProbe.barrier = name;
}, barrier);

export const held = (page: Page) => page.waitForFunction(() => window.streamProbe.holding);

export async function drain(page: Page) {
    await page.evaluate(async () => {
        await window.streamProbe.release();
        // Cross the frame-commit boundary before checking a previously correct UI.
        return new Promise<void>((done) => requestAnimationFrame(() => requestAnimationFrame(() => done())));
    });
}
