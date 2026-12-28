import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { Destination, ThemePreference } from '../../productShell/atelierTypes.ts';
import { useThemeStore } from '../../store/theme.ts';
import { Icon } from './ui.tsx';

interface AtelierHeaderProps {
    destination: Destination;
    labOpen: boolean;
    onPlay(): void;
    onLab(): void;
    onShare(): void;
    onLessons(): void;
    onHelp(): void;
}

const THEMES: readonly [ThemePreference, string][] = [['system', 'System colors'], ['light', 'Light'], ['dark', 'Dark']];

export function AtelierHeader({ destination, labOpen, onPlay, onLab, onShare, onLessons, onHelp }: AtelierHeaderProps) {
    const header = useRef<HTMLElement>(null);
    useLayoutEffect(() => {
        const element = header.current;
        if (!element) return;
        const sync = () => document.documentElement.style.setProperty('--atelier-header-height', `${element.offsetHeight}px`);
        sync();
        const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(sync);
        observer?.observe(element);
        return () => { observer?.disconnect(); document.documentElement.style.removeProperty('--atelier-header-height'); };
    }, []);
    const [open, setOpen] = useState(false);
    const ref = useRef<HTMLDivElement>(null);
    const trigger = useRef<HTMLButtonElement>(null);
    const preference = useThemeStore((s) => s.preference);
    const setPreference = useThemeStore((s) => s.setPreference);
    useEffect(() => {
        if (!open) return;
        ref.current?.querySelector<HTMLButtonElement>('[role^="menuitem"]')?.focus();
        const outside = (event: PointerEvent) => { if (event.target instanceof Node && !ref.current?.contains(event.target)) setOpen(false); };
        document.addEventListener('pointerdown', outside);
        return () => document.removeEventListener('pointerdown', outside);
    }, [open]);
    const choose = (action: () => void) => () => { setOpen(false); trigger.current?.focus(); action(); };
    return <header ref={header} className="atelier-header">
        <span className="atelier-wordmark">NN·FORGE</span>
        <nav aria-label="Main navigation">
            <button type="button" aria-current={destination === 'playground' ? 'page' : undefined} onClick={onPlay}>Play</button>
            <button type="button" aria-expanded={labOpen} aria-controls="lab" onClick={onLab}>Lab</button>
        </nav>
        <div className="atelier-header-end">
            <button type="button" onClick={onShare}>Share</button>
            <div className="atelier-menu" ref={ref}><button ref={trigger} className="atelier-icon-button" type="button" aria-label="More" aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)}><Icon name="more" /></button>
                {open && <div role="menu" aria-label="More" className="atelier-menu-items" onKeyDown={(event) => {
                    const items = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('button'));
                    const index = items.indexOf(document.activeElement as HTMLButtonElement);
                    if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); setOpen(false); trigger.current?.focus(); }
                    const next = event.key === 'ArrowDown' ? (index + 1) % items.length : event.key === 'ArrowUp' ? (index + items.length - 1) % items.length : event.key === 'Home' ? 0 : event.key === 'End' ? items.length - 1 : -1;
                    if (next >= 0) { event.preventDefault(); event.stopPropagation(); items[next].focus(); }
                    if (event.key === 'Tab') setOpen(false);
                }}>
                    <button type="button" role="menuitem" onClick={choose(onLessons)}>Lessons</button>
                    <button type="button" role="menuitem" onClick={choose(onHelp)}>Shortcuts & help</button>
                    <div role="group" aria-label="Color theme">{THEMES.map(([id, label]) => <button key={id} type="button" role="menuitemradio" aria-checked={preference === id} onClick={() => setPreference(id)}>{label}</button>)}</div>
                </div>}
            </div>
        </div>
    </header>;
}
