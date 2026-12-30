<script lang="ts">
	import Toast from '$lib/components/navigation/Toast.svelte';
	import { slide } from 'svelte/transition';
	import { results, clearResults } from '$lib/stores/results';
	import { logToolsVisible } from '$lib/stores/ui';

	function handleClearLogs() {
		if (confirm('Clear all logs?')) {
			clearResults();
		}
	}
</script>

<div class="max-w-7xl mx-auto space-y-6" class:pb-24={$logToolsVisible}>
	<div class="bg-gray-800 rounded-lg shadow-lg p-6">
		{#if $results.length === 0}
			<p class="text-gray-500 text-center py-8">No results logged yet</p>
		{:else}
			<div class="space-y-4">
				{#each $results as result, index (index)}
					<div class="border border-gray-200/20 bg-gray-200/5 rounded-lg p-4">
						<div class="flex items-center gap-2 mb-3">
							{#if result.used_sdm}
								<span class="px-3 py-1 bg-teal-100 text-teal-700 rounded-full text-sm font-medium">
									SDM
								</span>
							{/if}
							{#if result.used_llm}
								<span class="px-3 py-1 bg-blue-100 text-blue-700 rounded-full text-sm font-medium">
									LLM
								</span>
							{/if}
							{#if result.processing_time_ms}
								<span class="ml-auto text-sm text-gray-500">
									{result.processing_time_ms.toFixed(2)}ms
								</span>
							{/if}
						</div>

						<div class="bg-gray-50 p-3 rounded">
							<p class="text-sm text-gray-800 line-clamp-3">{result.combined_answer || 'No answer'}</p>
						</div>
					</div>
				{/each}
			</div>
		{/if}
	</div>
</div>

{#if $logToolsVisible}
	<div
		class="fixed md:bottom-[60px] bottom-[100px] left-0 md:left-16 right-0 z-10 px-0 md:px-6 "
		transition:slide={{ duration: 200 }}
	>
		<div class="max-w-7xl mx-auto flex justify-end bg-gradient-to-r from-gray-900 via-gray-800 to-gray-900 rounded-t-2xl border-t border-gray-600 backdrop-blur p-3 shadow-lg">
			<button
				onclick={handleClearLogs}
				class="px-4 py-2 bg-red-500/10 text-red-400 rounded-lg hover:bg-red-500/20 transition"
			>
				Clear Log
			</button>
		</div>
	</div>
{/if}

<Toast />