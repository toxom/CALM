<script lang="ts">
	import { currentMode } from '$lib/stores/app';
	import { setMode } from '$lib/api/client';
	import { showToast } from '$lib/stores/toast';
	import { PUBLIC_API_BASE } from '$env/static/public';

	let { onClose } = $props<{ onClose: () => void }>();

	async function handleModeChange(mode: 'binary' | 'ternary') {
		try {
			await setMode(mode);
			currentMode.set(mode);
			showToast(`Mode switched to: ${mode.toUpperCase()}`, 'success');
		} catch (error) {
			showToast('Failed to change mode', 'error');
		}
	}

	function handleBackdrop(e: MouseEvent) {
		if (e.target === e.currentTarget) onClose();
	}
</script>

<svelte:window onkeydown={(e) => e.key === 'Escape' && onClose()} />

<div
	class="fixed inset-0 z-[100] flex items-center justify-center bg-black/60 backdrop-blur-sm p-4"
	role="presentation"
	onclick={handleBackdrop}
>
	<div
		class="w-full max-w-lg max-h-[90vh] overflow-y-auto bg-gray-800 border border-gray-700 rounded-2xl shadow-2xl p-6"
		role="dialog"
		aria-modal="true"
		aria-label="Configuration"
	>
		<div class="flex items-center justify-between mb-6">
			<h2 class="text-xl font-bold text-gray-100">Configuration</h2>
			<button
				onclick={onClose}
				class="p-1.5 rounded-lg text-gray-400 hover:text-white hover:bg-gray-700 transition"
				aria-label="Close"
			>
				<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
					<line x1="18" y1="6" x2="6" y2="18" />
					<line x1="6" y1="6" x2="18" y2="18" />
				</svg>
			</button>
		</div>

		<div class="space-y-6">
			<div>
				<h3 class="text-lg font-semibold mb-3 text-gray-100">SDM Mode</h3>
				<div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
					<button
						onclick={() => handleModeChange('binary')}
						class="p-4 border rounded-lg transition text-left {$currentMode === 'binary' ? 'border-teal-600 bg-teal-900 text-teal-300' : 'border-gray-700 bg-gray-700 hover:border-teal-300 text-gray-400'}"
					>
						<div class="text-xl mb-2">🔲</div>
						<div class="font-semibold">Binary Mode</div>
						<div class="text-sm text-gray-400 mt-1">0/1 activation</div>
					</button>

					<button
						onclick={() => handleModeChange('ternary')}
						class="p-4 border rounded-lg transition text-left {$currentMode === 'ternary' ? 'border-teal-600 bg-teal-900 text-teal-300' : 'border-gray-700 bg-gray-700 hover:border-teal-300 text-gray-400'}"
					>
						<div class="text-xl mb-2">◬</div>
						<div class="font-semibold">Ternary Mode</div>
						<div class="text-sm text-gray-400 mt-1">-1/0/1 activation</div>
					</button>
				</div>
			</div>

			<div class="border-t pt-6 border-gray-700">
				<h3 class="text-lg font-semibold mb-3 text-gray-200">Current Settings</h3>
				<div class="bg-gray-700 p-4 rounded-lg">
					<div class="flex justify-between py-2">
						<span class="text-gray-400">Active Mode:</span>
						<span class="font-semibold text-teal-500">{$currentMode.toUpperCase()}</span>
					</div>
					<div class="flex justify-between gap-4 py-2">
						<span class="text-gray-400">API Endpoint:</span>
						<span class="font-mono text-sm text-gray-300 break-all text-right">{PUBLIC_API_BASE}</span>
					</div>
				</div>
			</div>
		</div>
	</div>
</div>
