import { lazy, Suspense, type ComponentType, type ReactNode } from 'react';
import { ErrorBoundary } from './ErrorBoundary.tsx';

class ViewLoadError extends Error {}

export function lazyView<Props>(load: () => Promise<ComponentType<Props>>) {
    return lazy(async () => {
        try {
            return { default: await load() };
        } catch (cause) {
            throw new ViewLoadError('The code for this view could not be loaded.', { cause });
        }
    });
}

const loading = <p role="status">Loading workspace…</p>;
const canRetryView = (error: Error) => !(error instanceof ViewLoadError);

export function OptionalView({ title, children }: { title: string; children: ReactNode }) {
    return <ErrorBoundary title={title} description="Choose another view to continue your experiment." canRetry={canRetryView}>
        <Suspense fallback={loading}>{children}</Suspense>
    </ErrorBoundary>;
}
