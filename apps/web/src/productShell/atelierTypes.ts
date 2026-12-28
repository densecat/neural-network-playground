export type Destination = 'playground' | 'lessons';
export const LAB_SECTIONS = ['setup', 'numbers', 'hood', 'saved', 'code'] as const;
export type LabSection = typeof LAB_SECTIONS[number];
export type SetupTab = 'dataset' | 'network' | 'training';
export type InspectTab = 'trace' | 'activations' | 'gradients';
export type ThemePreference = 'system' | 'light' | 'dark';
