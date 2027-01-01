import { writable } from 'svelte/store';
import { showToast } from './toast';

export const currentMode = writable<'binary' | 'ternary'>('binary');
export const currentView = writable<'query' | 'patterns' | 'config' | 'logs'>('query');

let isInitialized = false;

// Subscribe to mode changes and show toast (skip first call)
currentMode.subscribe((mode) => {
	if (isInitialized && mode) {
		showToast(`Mode switched to: ${mode.toUpperCase()}`, 'info');
	}
});

// Set flag after initial subscriptions
setTimeout(() => {
	isInitialized = true;
}, 0);