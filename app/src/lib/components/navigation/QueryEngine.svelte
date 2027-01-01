<script lang="ts">
	import { currentMode } from '$lib/stores/app';
	import { PUBLIC_API_BASE } from '$env/static/public';
	import { onMount } from 'svelte';

	type OllamaModel = {
		name: string;
		size?: number;
		modified?: string;
	};

	let { onQuery } = $props<{
		onQuery: (query: string, useSystem2: boolean, model: string) => void;
	}>();

	let query = $state('');
	let useSystem2 = $state(true);
	let isLoading = $state(false);
	let models = $state<OllamaModel[]>([]);
	let selectedModel = $state<string>('');

	async function handleSubmit() {
		console.log('handleSubmit fired', { query, useSystem2, selectedModel });
		if (query.trim() && !isLoading) {
			isLoading = true;
			try {
				console.log('calling onQuery...');
				await onQuery(query, useSystem2, selectedModel);
				console.log('onQuery done');
			} catch (error) {
				console.error('❌ Query failed:', error);
			} finally {
				isLoading = false;
			}
		}
	}
	function toggleMode() {
		currentMode.update(m => m === 'binary' ? 'ternary' : 'binary');
	}

	onMount(async () => {
		try {
			const res = await fetch(`${PUBLIC_API_BASE}/llm/models`);
			const data = await res.json();
			models = data.models ?? [];
			if (models.length > 0) {
				selectedModel = models[0].name;
			}
		} catch {
			console.error('Failed to load models');
		}
	});
</script>

<div class="bg-gradient-to-r from-gray-900 via-gray-800 to-gray-900 rounded-t-2xl border-t border-gray-600 shadow-lg py-2 md:p-6 backdrop-blur ">	
	<div class="flex flex-wrap px-2 items-center justify-between mb-2">
		<!-- <div class="flex flex-wrap items-center gap-2">
			<h2 class="text-xl font-bold text-gray-100">Query Engine</h2>
			<div class="flex items-center gap-1">
				<span class="text-gray-600 text-sm">API:</span>
				<span class="font-mono text-xs text-gray-500">{PUBLIC_API_BASE}</span>
			</div>
		</div> -->

		<div class="flex flex-wrap overflow-x-auto items-end gap-1 md:gap-2 py-2">
			<div class="flex flex-row items-center gap-2">
				<!-- Model select — fixed width so toggle doesn't shift -->
				<div class="w-44">
					{#if useSystem2}
						<select class="md:text-sm text-xs border bg-gray-900 border-gray-700 text-gray-500 rounded-xl px-2 py-1 w-full" bind:value={selectedModel}>
							{#each models as model (model.name)}
								<option value={model.name}>{model.name}</option>
							{/each}
						</select>
					{/if}
				</div>

				<!-- LLM Toggle -->
				<label class="flex items-center gap-2 cursor-pointer">
					<span class="text-sm text-gray-700">LLM</span>
					<button
						type="button"
						onclick={() => useSystem2 = !useSystem2}
						class="relative inline-flex h-6 w-11 items-center rounded-full transition-colors {useSystem2 ? 'bg-teal-600' : 'bg-gray-300'}"
					>
						<span class="inline-block h-4 w-4 transform rounded-full bg-white transition-transform {useSystem2 ? 'translate-x-6' : 'translate-x-1'}"></span>
					</button>
				</label>

			<!-- Mode Toggle -->
			<label class="flex items-center gap-2 cursor-pointer">
				<span class="text-sm text-gray-700">{$currentMode === 'binary' ? 'Binary' : 'Ternary'}</span>
				<button
					type="button"
					onclick={toggleMode}
					class="relative inline-flex h-6 w-11 items-center rounded-full transition-colors {$currentMode === 'ternary' ? 'bg-teal-700' : 'bg-teal-400'}"
				>
					<span class="inline-block h-4 w-4 transform rounded-full bg-white transition-transform {$currentMode === 'ternary' ? 'translate-x-6' : 'translate-x-1'}"></span>
				</button>
			</label>
			</div>

		</div>
	</div>

	<!-- Query Input -->
	<div class="mb-4 md:px-0 px-2">
		<textarea
			bind:value={query}
			placeholder="Ask a question or analyze your data..."
			class="w-full px-4 py-3 bg-gray-900 transition-all ease-in text-white border max-h-[50px] border-gray-700 rounded-xl outline-none focus:bg-black focus:max-h-full focus:ring-1 focus:ring-teal-500/50 focus:border-transparent resize-none"
			rows="4"
			disabled={isLoading}
		></textarea>
	</div>

	<!-- Submit Button -->
	<div class="flex items-center justify-end md:px-0 px-2">
		<button
			onclick={handleSubmit}
			disabled={isLoading}
			class="flex flex-1 justify-center px-6 py-3 bg-gradient-to-r from-teal-600 to-teal-800 text-white rounded-lg hover:from-teal-700 hover:to-teal-900 transition font-semibold disabled:opacity-50 disabled:cursor-not-allowed flex items-center gap-2"
		>
			{#if isLoading}
				<svg class="animate-spin h-5 w-5" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
					<circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
					<path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
				</svg>
				Processing...
			{:else}
				⚡ Query
			{/if}
		</button>
	</div>
</div>