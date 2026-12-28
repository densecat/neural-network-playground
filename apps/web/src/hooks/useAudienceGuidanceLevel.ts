import { GUIDANCE_LEVELS } from '../productShell/audienceProfiles.ts';
import { useLayoutStore } from '../store/useLayoutStore.ts';

export function useAudienceGuidanceLevel() {
    const audienceMode = useLayoutStore((state) => state.audienceMode);
    return GUIDANCE_LEVELS[audienceMode];
}
