import { writable } from 'svelte/store';

interface Toast {
	message: string;
	type: 'success' | 'error' | 'info';
	show: boolean;
}

export const toast = writable<Toast>({ message: '', type: 'success', show: false });

export function showToast(message: string, type: Toast['type'] = 'success') {
	toast.set({ message, type, show: true });
	setTimeout(() => {
		toast.update(t => ({ ...t, show: false }));
	}, 3000);
}