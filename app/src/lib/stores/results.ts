import { writable } from 'svelte/store';
import type { HybridResponse } from '$lib/api/client';
import { browser } from '$app/environment';

const stored = browser ? localStorage.getItem('results') : null;
const initial: HybridResponse[] = stored ? JSON.parse(stored) : [];

export const results = writable<HybridResponse[]>(initial);

if (browser) {
    results.subscribe(value => {
        localStorage.setItem('results', JSON.stringify(value));
    });
}

export function addResult(result: HybridResponse) {
    results.update(r => [result, ...r]);
}

export function clearResults() {
    results.set([]);
    if (browser) localStorage.removeItem('results'); 
}