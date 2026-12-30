<script lang="ts">
	import Toast from '$lib/components/navigation/Toast.svelte';
	import { currentMode } from '$lib/stores/app';
	import { setMode } from '$lib/api/client';
	import { showToast } from '$lib/stores/toast';
	
	async function handleModeChange(mode: 'binary' | 'ternary') {
		try {
			await setMode(mode);
			currentMode.set(mode);
			showToast(`Mode switched to: ${mode.toUpperCase()}`, 'success');
		} catch (error) {
			showToast('Failed to change mode', 'error');
		}
	}
</script>

<div class="max-w-4xl mx-auto space-y-6">
	<div class="bg-gray-800 rounded-lg shadow-lg p-6">
		<!-- <h2 class="text-2xl font-bold mb-6 text-gray-100">Configuration</h2> -->
		
		<div class="space-y-6">
			<div>
				<h3 class="text-lg font-semibold mb-3 text-gray-100">SDM Mode</h3>
				<div class="grid grid-cols-1 md:grid-cols-3 gap-4">
                <button
                    onclick={() => handleModeChange('binary')}
                    class="p-4 border rounded-lg transition {$currentMode === 'binary' ? 'border-teal-600 bg-teal-900 text-teal-300' : 'border-gray-700 bg-gray-700 hover:border-teal-300 text-gray-400'}"
                >
                    <div class="text-xl mb-2">🔲</div>
                    <div class="font-semibold">Binary Mode</div>
                    <div class="text-sm text-gray-400 mt-1">0/1 activation</div>
                </button>

                <button
                    onclick={() => handleModeChange('ternary')}
                    class="p-4 border rounded-lg transition {$currentMode === 'ternary' ? 'border-teal-600 bg-teal-900 text-teal-300' : 'border-gray-200 bg-gray-700 hover:border-teal-300 text-gray-400'}"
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
					<div class="flex justify-between py-2">
						<span class="text-gray-400">API Endpoint:</span>
						<span class="font-mono text-sm text-gray-300">http://localhost:8000</span>
					</div>
				</div>
			</div>
		</div>
	</div>
</div>

<Toast />